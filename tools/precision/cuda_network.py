"""Fixed wide Network/Neural steps with device-resident nodes and ordered CSR edges."""
from array import array
import ast
from contextlib import ExitStack
import ctypes as C

import gmpy2 as g

from cuda_runtime import I, Module, P, Size, _cuda, ref
from cuda_step import _read, _sources
from runner import decoded, encoded
from vector_problem import _source


def _expression(node, dims, constants):
    # Only emit fixed tokens and integer indices from the bound expression.
    # Decimal literals are supplied as IEEE bits, never as NVRTC source.
    def emit(child):
        return _expression(child, dims, constants)
    if isinstance(node, ast.Name):
        if node.id == "K":
            return "w"
        if node.id == "pi":
            constants.append(g.const_pi())
            return f"constants[{len(constants)-1}]"
        i = int(node.id[1:])
        if i < dims:
            return ("u" if node.id[0]=="u" else "v")+f"[{i}]"
        return ("b" if node.id[0]=="u" else "a")+f"[{i-dims+1}]"
    if isinstance(node, ast.Constant):
        constants.append(node.scalar)
        return f"constants[{len(constants)-1}]"
    if isinstance(node, ast.UnaryOp):
        sign = "-" if isinstance(node.op,ast.USub) else "+"
        return f"({sign}{emit(node.operand)})"
    ops = {ast.Add:"+", ast.Sub:"-", ast.Mult:"*", ast.Div:"/"}
    if isinstance(node, ast.BinOp) and type(node.op) in ops:
        return f"({emit(node.left)} {ops[type(node.op)]} {emit(node.right)})"
    if isinstance(node, ast.Call) and node.func.id in ("abs","sqrt"):
        op = "fabs" if node.func.id=="abs" else "sqrt"
        return f"{op}({emit(node.args[0])})"
    raise NotImplementedError


def samples(pb, progress, initial, incoming, stride, status=None, symmetry=None):
    if not pb.cuda or pb.bits<=64 or pb.adaptive or pb.extra:
        return None
    if pb.transient+pb.steps>=2**63:
        return None
    constants = [pb.a["h"],pb.a["maximum"]]
    codes, cases = {}, []
    for edges in incoming:
        for _,weight,law in edges:
            if not g.is_finite(weight):
                return None
            if id(law) in codes:
                continue
            codes[id(law)] = len(cases)
            try:
                ops = "".join(f"c[{k}]+={_expression(fn.tree,pb.dims,constants)};" for k,fn in law)
            except NotImplementedError:
                return None  # Transcendentals and powers keep their MPFR semantics.
            cases.append(f"case {len(cases)}: {ops} break;")
    schedule = int(pb.job.get("neural_schedule",-1))
    pb._report(0,"compiling")
    body = _source(pb.folder,"body")
    source,headers = _sources(pb.bits,pb.dims,body,"")
    source += f"\n#define NET_SCHEDULE {schedule}\n#define NET_PARAMS {pb.nparams+5}\n"
    source += _read("cuda_network.cuh").replace("NET_LAWS","\n".join(cases))
    workload = (pb.transient+pb.steps)*pb.n
    optimize = len(body)<16384 and (workload>=50000 or (len(body)<4096 and workload>=128))
    mod = Module(pb.bits,source,headers,False,optimize=optimize,entry=b"network_run")
    pb._report(0,"integrating")
    return _run(pb,mod,schedule,progress,initial,incoming,codes,constants,stride,status,symmetry)


def _run(pb,mod,schedule,progress,initial,incoming,codes,constants,stride,status,symmetry):
    d,n,bits,dim = mod.driver,pb.n,pb.bits,pb.dims
    size = bits//8
    pitch = n*dim*size
    total = pb.transient+pb.steps
    with ExitStack() as stack:
        def alloc(length):
            ptr = P()
            _cuda(d.cuMemAlloc_v2,ref(ptr),Size(max(1,length)))
            stack.callback(d.cuMemFree_v2,ptr)
            return ptr

        def upload(data):
            ptr = alloc(len(data))
            if data:
                _cuda(d.cuMemcpyHtoD_v2,ptr,data,Size(len(data)))
            return ptr

        def wide(values):
            payload = bytearray()
            for index,x in enumerate(values):
                if index%65536==0:
                    pb._check()
                payload.extend(encoded(x,bits))
            return upload((C.c_char*len(payload)).from_buffer(payload))

        def event():
            ev = P()
            _cuda(d.cuEventCreate,ref(ev),0)
            stack.callback(d.cuEventDestroy_v2,ev)
            return ev

        offsets = array("i",[0])
        for edges in incoming:
            offsets.append(offsets[-1]+len(edges))
        params = (pb._values(x[dim:],symmetry[i] if symmetry is not None else None)
                  for i,x in enumerate(initial))
        graph = [wide(v for row in params for v in row),upload(offsets.tobytes()),
                 upload(array("i",(i for edges in incoming for i,_,_ in edges)).tobytes()),
                 upload(array("i",(codes[id(law)] for edges in incoming for _,_,law in edges)).tobytes()),
                 wide(w for edges in incoming for _,w,_ in edges),wide(constants)]
        state = wide(v for row in initial for v in row[:dim])
        dest = alloc(pitch)
        stages = []
        sums = P()
        if schedule in (2,3):
            temp = alloc(pitch)
            stages = [temp]
            if schedule==3:
                stages += [alloc(pitch),temp]
                sums = alloc(pitch)
        # A normal chunk returns one error word, even for millions of nodes.
        # Only Network needs per-node flags on the first divergent step.
        status_bytes = 4*(1+n if schedule<0 else 1)
        failed = alloc(status_bytes)
        _cuda(d.cuMemsetD8_v2,failed,0x7f,Size(status_bytes))
        error = I()
        chunk = max(1,min(64,(64<<20)//pitch*stride,262144//(n*(len(stages)+1))))
        output = alloc(pitch*((chunk+stride-1)//stride))
        start,end = event(),event()
        if not pb.transient:
            yield 0,[x[:dim] for x in initial]
        for base in range(0,total,chunk):
            pb._check()
            if schedule<0:
                if not progress(base*100//total):
                    raise RuntimeError("Cancelled")
            else:
                pb._report(95*base/total,"integrating")
            _cuda(d.cuEventRecord,start,None)
            records = []
            for step in range(base+1,min(total,base+chunk)+1):
                slot = -1
                if step>=pb.transient and (step-pb.transient)%stride==0:
                    slot = len(records)
                    records.append(step)
                current = state
                for phase,target in enumerate([*stages,dest]):
                    args = [state,current,target,sums,*graph,failed,output,I(n),
                            C.c_longlong(step-1),I(step-base),I(phase),I(slot)]
                    pointers = (P*len(args))(*(C.addressof(arg) for arg in args))
                    _cuda(d.cuLaunchKernel,mod.fn,(n+31)//32,1,1,32,1,1,0,None,pointers,None)
                    current = target
                state,dest = dest,state
            _cuda(d.cuEventRecord,end,None)
            _cuda(d.cuEventSynchronize,end)
            ms = C.c_float()
            _cuda(d.cuEventElapsedTime,ref(ms),start,end)
            pb.ms.append(ms.value)
            _cuda(d.cuMemcpyDtoH_v2,ref(error),failed,Size(4))
            first = 0 if error.value==0x7f7f7f7f else error.value//16
            if first:
                records = [k for k in records if k<base+first]
            if records:
                buf = C.create_string_buffer(pitch*len(records))
                _cuda(d.cuMemcpyDtoH_v2,buf,output,Size(len(buf)))
                pb.hash.update(buf)
                raw = buf.raw
                for r,step in enumerate(records):
                    values = tuple(decoded(raw[i:i+size],bits) for i in range(r*pitch,(r+1)*pitch,size))
                    yield step,[values[i:i+dim] for i in range(0,len(values),dim)]
            if first:
                if schedule<0:
                    errors = (I*(n+1))()
                    _cuda(d.cuMemcpyDtoH_v2,errors,failed,Size(status_bytes))
                    status[:] = [int(e==first) for e in errors[1:]]
                    return
                if error.value%4==0:
                    raise ValueError("Nonfinite input")
                if error.value%4==1:
                    raise ArithmeticError("Divergent Neural node")
                raise ArithmeticError("Neural node exceeded the divergence bound")
