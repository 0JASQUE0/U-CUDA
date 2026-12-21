"""Build the actual fixed or adaptive KRS as a CUDA kernel in its selected arithmetic."""
import ctypes as C
import hashlib
from pathlib import Path
import re

import gmpy2 as g

import compiled_step as cpu
from cuda_runtime import Module
from cuda_special import special_source, _coefficients
from runner import encoded, decoded, require, MAX_ROWS, MAX_STEPS


def _read(name):
    return Path(__file__).with_name(name).read_text(encoding="utf-8")


def _constants(bits, values):
    with g.ieee(bits) as ctx:
        xs = [g.mpfr(k,ctx.precision,0) for k in values]
        if bits<=64:
            kind = "unsigned" if bits==32 else "unsigned long long"
            def hex_bits(x):
                value = int.from_bytes(encoded(x,bits),"little") if g.is_finite(x) else (0x7f800000 if bits==32 else 0x7ff0000000000000)
                return hex(value)+("U" if bits==32 else "ULL")
            nums = ",".join(map(hex_bits,xs))
            return "__device__ const "+kind+" literal_bits[] = {"+nums+"};\n#define ucuda_lit ((const numb*)literal_bits)\n"
        return _coefficients(bits,"literal_bits",xs)+"#define ucuda_lit ((const numb*)literal_bits)\n"


def _scalar(bits,lit):
    ctx=g.ieee(bits)
    def const(x):
        k=lit.setdefault(str(x),len(lit))
        return f"ucuda_lit[{k}]"
    prefix=f"""
#define KRS_BITS {bits}
#define KRS_PREC {ctx.precision}
#define KRS_EMIN ({ctx.emin})
#define KRS_EMAX {ctx.emax}
#define UCUDA_AD_EXACT_CTL 1
#define UCUDA_PI {const(g.const_pi())}
#define UCUDA_EULER {const(g.exp(1))}
#define UCUDA_NUMB_EPS {const(g.mul_2exp(g.mpfr(1),1-ctx.precision))}
#define krs_big {const("1e"+str({32:38,64:300,128:4900,256:78900}[bits]))}
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#define NAN __int_as_float(0x7fc00000)
#endif
"""
    if bits<=64:
        typ="float" if bits==32 else "double"
        return prefix+f"using numb={typ};\n#define UCUDA_NUMB_TYPE numb\n",""
    terms,odd=(36,27) if bits==128 else (60,53)
    with g.ieee(bits):
        high=g.log(2)
    math=f"""
#define log_two {const(high)}
#define log_two_tail {const(g.log(2)-high)}
#define log_ten {const(g.log(10))}
#define EXP_TERMS {terms}
#define LOG_TERMS {odd}
"""
    math+=_coefficients(bits,"inv_fact_bits",[g.mpfr(1)/g.fac(k+1) for k in range(terms)])
    math+=_coefficients(bits,"inv_odd_bits",[g.mpfr(1)/(2*k+1) for k in range(odd)])
    math+="#define inv_fact ((const numb*)inv_fact_bits)\n#define inv_odd ((const numb*)inv_odd_bits)\n"
    return prefix+_read("cuda_numb.cuh"),math+_read("cuda_exp.cuh")+special_source(bits)


def _user_code(source,lit):
    code=cpu._rewrite(source,lit)
    # NVRTC does not ship <limits>. Match the numeric_limits subset available
    # to local CPU schemes and avoid promotion of sqrt(2), nextafter(0,1), etc.
    code=re.sub(r"std::numeric_limits\s*<\s*numb\s*>","KrsLimits",code)
    names="|".join(sorted(cpu._MATH-{"min","max","abs","isfinite","isinf","isnan","signbit"}))
    return re.sub(rf"\b({names})\(\s*([+-]?\d+)\s*(?=[,)])",r"\1(numb(\2)",code)


def _limits(bits):
    with g.ieee(bits) as ctx:
        end=g.next_below(g.mpfr("inf"))
        denorm=g.mul_2exp(g.mpfr(1),ctx.emin-1)
        normal=g.mul_2exp(g.mpfr(1),ctx.emin+ctx.precision-2)
    return f"""
struct KrsLimits {{
    static constexpr bool is_specialized=true;
    static constexpr int digits=KRS_PREC, max_digits10={ {32:9,64:17,128:36,256:73}[bits] };
    static constexpr int min_exponent=KRS_EMIN+KRS_PREC-1, max_exponent=KRS_EMAX;
    static numb epsilon() {{ return UCUDA_NUMB_EPS; }}
    static numb denorm_min() {{ return from_text("{denorm}"); }}
    static numb min() {{ return from_text("{normal}"); }}
    static numb max() {{ return from_text("{end}"); }}
    static numb lowest() {{ return -max(); }}
    static numb infinity() {{ return INFINITY; }}
    static numb quiet_NaN() {{ return NAN; }}
}};
"""


def _sources(bits,dim,body,extra):
    _,config,adaptive,bdf,*_=cpu._inputs()
    lit={}
    def text_literals(value):
        def replace(m):
            return f"ucuda_lit[{lit.setdefault(m[1],len(lit))}]"
        return re.sub(r'from_text\("([+\-0-9.eE]+)"\)',replace,value)
    def adapt(code):
        # Local tables may contain high precision expressions, so their
        # initialization must run in device code instead of static storage.
        return text_literals(code.replace("nextafter(t, INFINITY)","nextafter(t, numb(INFINITY))").replace('nan("")',"NAN").replace("static const numb ","const numb ")
            .replace("__host__ __device__","__device__")
            .replace("__fdividef(1.0f, x)","(numb(1)/x)").replace("__log2f(x)","log2(x)"))
    with g.context(precision=620,emax=1073741823,emin=-1073741823,subnormalize=False):
        scalar,math=_scalar(bits,lit)
        math=text_literals(math)
    cfg=cpu._config(config.read_text("utf-8-sig"))
    cfg=cfg.replace("#ifdef __CUDA_ARCH__","#if 0")
    cfg=re.sub(r"^constexpr (?:double|numb) (\w+)\s*=\s*([^;]+);.*",r"#define \1 (\2)",cfg,flags=re.M)
    headers={"configCUDA.h":adapt(cpu._rewrite(cfg,lit))}
    if extra:
        lyap="UCUDA_AD_LYAPUNOV" in extra
        ad=adaptive.read_text("utf-8-sig").replace("__fdividef(1.0f, x)","(numb(1)/x)")
        headers["ucuda_adaptive.cuh"]=adapt(cpu._adaptive(ad,dim,lit,lyap))
        bd=bdf.read_text("utf-8-sig").replace("2.220446049250313e-16","UCUDA_NUMB_EPS")
        bd=cpu._bdf(bd,bits,lyap).replace("(numb)1e300","krs_big")
        headers["ucuda_bdf.cuh"]=adapt(cpu._rewrite(bd,lit))
        # Host-only shims from the CPU translation unit must not shadow NVRTC.
        extra=re.sub(r"#ifndef __(device|host|forceinline)__\n#define .*?\n#endif\n","",extra)
        if lyap:
            # Only the single-point worker owns a resumable frame. Native
            # continuation and chain solvers retain their original semantics.
            if "#define UCUDA_LYAP_SLICE " not in extra:
                extra="#define UCUDA_LYAP_SLICE (KRS_BITS<=64 ? 256 : 16)\n"+extra
        step=adapt(_user_code(extra,lit))+"\n"+_read("cuda_adaptive.cuh")
    else:
        step="__device__ void fixed_step(numb* X,const numb* a,numb h,numb ucuda_t) {\n"
        step+=adapt(_user_code(body,lit))+"\n}\n"+_read("cuda_fixed.cuh")
    if "KrsLimits" in step:
        math+=text_literals(_limits(bits))
    source=(f"#define AMOUNTOFX {dim}\n"+scalar+"\n"+_constants(bits,lit)+math+
            '\n#include "configCUDA.h"\n#line 1 "krs"\n'+step)
    return source,headers



class CudaStep:
    """One numerical scheme, dimension and binary format, per worker."""
    def __init__(self,bits,dim,body,extra_source="",*,optimize=False):
        require(bits in (32,64,128,256) and 0<dim<=MAX_ROWS,"Invalid KRS precision or dimension")
        self.bits,self.dim,self.size=bits,dim,bits//8
        self.ms,self.hash=[],hashlib.sha256()
        self.module=Module(bits,*_sources(bits,dim,body,extra_source),bool(extra_source),optimize)
        self.progress=None
        self.chunk=2048 if bits<=64 else max(4,min(256,64000//max(len(body),1)))

    def _launch(self,rows,args,capacity,adaptive,base=0,scale=1):
        n=len(rows)
        require(0<n<=MAX_ROWS and 0<=capacity<=MAX_ROWS,"Invalid CUDA grid")
        width=self.dim+int(adaptive)
        pitch=self.size*width*capacity
        require(bool(self.module.workspace)==adaptive,"Incorrect kernel type")
        with g.ieee(self.bits) as ctx:
            data=b"".join(encoded(g.mpfr(x,ctx.precision),self.bits) for row in rows for x in row)
            def pulse(ms,fraction):
                self.ms.append(ms)
                if self.progress: self.progress(base+scale*fraction)
            sizes,out,stats,_=self.module.run(data,args,n,n*pitch,n*7*self.size if adaptive else 0,
                                               getattr(self,"check",None),budget=self.chunk,pulse=pulse)
            def unpack(raw):
                self.hash.update(raw)
                return tuple(decoded(raw[i:i+self.size],self.bits) for i in range(0,len(raw),self.size))
            result=[]
            for lane,count in enumerate(sizes):
                if count==-4:
                    raise ValueError("Check adaptive tolerances and step bounds in this precision")
                if count==-5:
                    return None
                if count==-2:
                    result.append(None)
                    continue
                require(0<=count<=capacity,"Invalid CUDA result count")
                start=lane*pitch
                values=unpack(out[start:start+count*width*self.size])
                trajectory=[values[i:i+width] for i in range(0,len(values),width)]
                if adaptive:
                    counters=unpack(stats[lane*7*self.size:(lane+1)*7*self.size])
                    result.append(([(row[0],row[1:]) for row in trajectory],counters))
                else:
                    result.append(trajectory)
            return result

    @staticmethod
    def _one(result):
        if result is None:
            raise ArithmeticError("Integration diverged or the step cannot advance in this precision")
        return result

    def step(self,state,params,h,t,*,maximum=0):
        return self.series(state,params,h,t,1,maximum=maximum)[0]

    def series(self,state,params,h,t,steps,stride=1,*,maximum=0,offset=0):
        return self._one(self.series_batch([(state,params,h,t,maximum)],steps,stride,offset=offset)[0])

    def series_batch(self,seeds,steps,stride=1,*,offset=0):
        require(0<=steps<=MAX_STEPS and 1<=stride<=MAX_STEPS and steps%stride==0
                and 0<=offset<2**63-steps,"Invalid CUDA integration interval")
        if not seeds: return []
        npar=len(seeds[0][1])
        require(all(len(s)==self.dim and len(p)==npar for s,p,*_ in seeds),"Wrong KRS state size")
        result=[[] for _ in seeds]
        states=[s[0] for s in seeds]
        done=0
        # Bound result storage separately from the launch budget. Between launches
        # only control and timing cross the bus, including partial strides.
        cap=max(1,min(MAX_ROWS,(64*1024*1024)//(self.size*self.dim*len(seeds))))
        while done<steps:
            step=stride
            count=min((steps-done)//stride,cap)
            rows=[(*x,*p,h,t,bound) for x,(_,p,h,t,bound) in zip(states,seeds)]
            args=[C.c_int(npar),C.c_longlong(offset+done),C.c_int(count),C.c_int(step)]
            batch=self._launch(rows,args,count,False,done/steps,step*count/steps)
            done+=step*count
            for i,chunk in enumerate(batch):
                if chunk is None: result[i]=None
                elif result[i] is not None:
                    states[i]=chunk[-1]
                    if not done%stride: result[i].extend(chunk)
        return result

    def adaptive(self,inputs,*args):
        return self._one(self.adaptive_batch([inputs],*args)[0])

    def adaptive_batch(self,rows,npar,kind,samples,stride,initial,axis0,axis1,index,blocks,warm,renorm,limit):
        require(kind in range(4) and 0<=samples<=MAX_ROWS and 0<limit<=MAX_ROWS and
                0<stride<=MAX_STEPS and 0<=npar<=MAX_ROWS+5 and
                all(len(r)==self.dim+npar+7+3*(kind==3) for r in rows),"Invalid CUDA adaptive inputs")
        args=(npar,kind,samples,stride,initial,axis0,axis1,index,blocks,warm,renorm)
        require(all(-2**31<=arg<2**31 for arg in args),"CUDA argument outside int32")
        capacity=min(256,limit) if kind==1 else samples
        while True:
            batch=self._launch(rows,list(map(C.c_int,(*args,capacity))),capacity,True)
            if batch is not None: return batch
            require(kind==1 and capacity<limit,"Too many adaptive nodes. Increase decimation or the output limit.")
            capacity=min(2*capacity,limit)
