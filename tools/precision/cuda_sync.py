"""Batch independent fixed-step FastSync windows on CUDA."""
import ctypes as C
import gmpy2 as g

from cuda_runtime import Module
from cuda_step import _sources, _read
from runner import F, encoded, decoded, MAX_STEPS
from vector_problem import _source


def _master(pb, count, size, stride):
    # Consecutive windows overlap. Advance only the newly exposed part and
    # retain the absolute integer time index across batches, including gaps.
    h, state = pb.a["h"], pb.initial
    kernel, params = pb._kernel(), pb._values(pb.params)
    index = 0
    points = []
    def advance(n,step):
        nonlocal state,index
        result = kernel.series(state,params,h,F(0),n,step,offset=index,maximum=pb.a["maximum"])
        state = result[-1]
        index += n
        return result
    for first in range(0,count,size):
        start = pb.transient+first*stride
        while index<start:
            gap = min(start-index,MAX_STEPS)
            advance(gap,gap)
        if not points: points = [state]
        n = pb.window+(min(size,count-first)-1)*stride-len(points)
        if n: points.extend(advance(n,1))
        yield points
        points = points[size*stride:]


def _estimate(raw,bits,estimator,cycles,length,threshold):
    value = decoded(raw[:bits//8],bits,allow_nonfinite=True)
    if estimator in (1,3): return value
    if estimator>=4:
        ratio = g.sqrt(value)/g.sqrt(decoded(raw[bits//8:],bits,allow_nonfinite=True))
        if not g.is_finite(ratio) or (estimator!=4 and not ratio):
            raise ArithmeticError("Undefined FastSync contraction. Check initial states and error variable.")
        if estimator==4: return ratio
        return g.log10(ratio) if estimator==5 else g.log10(ratio)/cycles
    rms = g.sqrt(value/(length-1) if estimator==0 else value)
    return min(F(3),g.log10(max(threshold,rms)))


def rows(pb,progress,vectors,count,cycles,stride,slave_skip,initial,forward,backward,
         pid,bidir,obs,estimator,err_var,offset):
    bits,d,length = pb.bits,pb.dims,pb.window
    h,threshold = pb.a["h"],pb.a["fs_error_trs"]
    body = _source(pb.folder,"body")
    source,headers = _sources(bits,d,body,"")
    module = Module(bits,source+"\n"+_read("cuda_sync.cuh"),headers,False,True,entry=b"wide_sync")
    width = bits//8
    swap = pb.grid and pb.job.get("swap")=="1"
    shift = (2 if swap else 1) if offset else 0
    scratch = d*width*(6+(length if pb.grid else 0))
    size = min(32768,(64<<20)//scratch,max(1,(8<<20)//(d*width*(3+stride))))
    master = None if pb.grid else _master(pb,count,size,stride)
    steps = 2*cycles*(length-1)
    if pb.grid: steps += pb.transient+slave_skip+length-1
    params = pb._values(pb.params)
    def pack(row):
        return b"".join(encoded(x,bits) for x in row)
    gains = [r for pair in pid for r in pair] if pid else [(F(0),)*d]*4
    prefix = pack((*params,h,pb.a["maximum"],threshold,*forward,*backward))+b"".join(map(pack,gains))
    zeros = bytes(width*d)
    for first in range(0,count,size):
        if not progress(100*first/count): raise RuntimeError("Cancelled")
        n = min(size,count-first)
        data = bytearray(prefix)
        for i in range(first,first+n):
            x,y = list(pb.initial),list(initial)
            if pb.grid:
                for axis,value in zip(pb.axes,pb.coords(i)):
                    (y if swap else x)[int(axis[1:])] = value
            data.extend(pack(x)+pack(y))
            data.extend(pack(offset(i,j) for j in range(d)) if offset else zeros)
        if master:
            points = next(master)
            for point in points: data.extend(pack(point))
        args = [C.c_int(v) for v in (len(params),length,cycles,pb.transient,slave_skip,stride)]
        args.append(C.c_longlong(pb.transient+first*stride))
        args.extend(C.c_int(v) for v in (shift,bidir,int(bool(pid)),obs,estimator,err_var))
        def pulse(ms,fraction):
            pb.ms.append(ms)
            if not progress(100*(first+n*fraction)/count): raise RuntimeError("Cancelled")
        status,raw,_,_ = module.run(bytes(data),args,n,n*2*width,0,pb._check,
                steps=steps,budget=max(1,min(64,32000//max(len(body),1))//(1+bidir)),
                pulse=pulse,scratch_bytes=scratch*n,early_exit=True)
        pb.hash.update(raw)
        for lane,code in enumerate(status):
            i = first+lane
            try:
                if code<0: raise ArithmeticError("Nonfinite FastSync trajectory")
                value = _estimate(raw[2*lane*width:2*(lane+1)*width],bits,estimator,cycles,length,threshold)
            except ArithmeticError:
                if not pb.grid: raise
                value = F("nan")
            if pb.grid:
                yield i%pb.n,i//pb.n,*pb.coords(i),value,F(0),int(g.is_finite(value)),F(0)
            else:
                point = points[lane*stride]
                x,y,z = (point+(F(0),F(0)))[:3]
                t = (pb.transient+i*stride)*h
                vectors.writerow((i,0,t,value,*point))
                yield i,0,x,y,value,z,0,t
