"""NVRTC + nvJitLink for trusted generated U-CUDA methods on Windows."""
import ctypes as C
from contextlib import ExitStack
import functools
import hashlib
import os
from pathlib import Path
import re
import sys
import tempfile
import weakref
import runner

P, I, Size = C.c_void_p, C.c_int, C.c_size_t
ref = C.byref


def _check(rc, name):
    if rc:
        raise RuntimeError(f"{name} failed ({rc})")


def _strings(items):
    return (C.c_char_p*len(items))(*(s.encode("utf-8") for s in items))


@functools.cache
def _libraries():
    home = Path(sys._MEIPASS if getattr(sys,"frozen",False)
                else os.environ.get("PRECISION_DLL_ROOT", Path(__file__).parent)).resolve()
    _, info = runner.device()
    arch = re.search(r"\bsm_\d+", info)[0]
    with os.add_dll_directory(str(home)):
        rtc = C.CDLL(str(home/"nvrtc64_130_0.dll"), winmode=0x1100)
        rtc.builtins = C.CDLL(str(home/'nvrtc-builtins64_135.dll'), winmode=0x1100)
        jit = C.CDLL(str(home/"nvJitLink_130_0.dll"), winmode=0x1100)
    driver = C.WinDLL("nvcuda.dll",winmode=0x800)
    _check(driver.cuInit(0),"cuInit")
    context = P()
    _check(driver.cuCtxGetCurrent(ref(context)),"cuCtxGetCurrent")
    if not context:
        _check(driver.cuDevicePrimaryCtxRetain(ref(context),0),"cuDevicePrimaryCtxRetain")
        _check(driver.cuCtxSetCurrent(context),"cuCtxSetCurrent")
        import atexit
        atexit.register(driver.cuDevicePrimaryCtxRelease_v2,0)
    return home,arch,rtc,jit,driver


def _nvrtc(rtc,arch,source,headers,relocatable,optimize):
    opts = ["--std=c++17","--device-as-default-execution-space","--gpu-architecture="+arch,
            "--fmad=false","--ftz=false","--prec-sqrt=true","--prec-div=true","--disable-warnings"]
    if not optimize:
        opts.append("--Ofast-compile=max")
    if relocatable:
        opts.append("--relocatable-device-code=true")
    prog = P()
    _check(rtc.nvrtcCreateProgram(ref(prog),source.encode(),b"step.cu",len(headers),
                                   _strings(headers.values()),_strings(headers)), "nvrtcCreateProgram")
    try:
        if rtc.nvrtcCompileProgram(prog,len(opts),_strings(opts)):
            size = Size()
            rtc.nvrtcGetProgramLogSize(prog,ref(size))
            log = C.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(prog,log)
            raise RuntimeError("CUDA KRS compilation failed\n"+log.value.decode("utf8","replace")[:6000])
        size = Size()
        _check(rtc.nvrtcGetCUBINSize(prog,ref(size)),"nvrtcGetCUBINSize")
        code = C.create_string_buffer(size.value)
        _check(rtc.nvrtcGetCUBIN(prog,code),"nvrtcGetCUBIN")
        return code.raw
    finally:
        rtc.nvrtcDestroyProgram(ref(prog))


def _link(jit,arch,code,library):
    link = P()
    _check(jit.nvJitLinkCreate(ref(link),1,_strings(["-arch="+arch])),"nvJitLinkCreate")
    try:
        for name,data in ((b"step.cubin",code),(b"wide.cubin",library)):
            _check(jit.nvJitLinkAddData(link,1,data,Size(len(data)),name),"nvJitLinkAddData")
        if jit.nvJitLinkComplete(link):
            size = Size()
            jit.nvJitLinkGetErrorLogSize(link,ref(size))
            log = C.create_string_buffer(size.value)
            jit.nvJitLinkGetErrorLog(link,log)
            raise RuntimeError("CUDA KRS link failed\n"+log.value.decode("utf8","replace")[:5000])
        size = Size()
        _check(jit.nvJitLinkGetLinkedCubinSize(link,ref(size)),"nvJitLinkGetLinkedCubinSize")
        result = C.create_string_buffer(size.value)
        _check(jit.nvJitLinkGetLinkedCubin(link,result),"nvJitLinkGetLinkedCubin")
        return result.raw
    finally:
        jit.nvJitLinkDestroy(ref(link))


def _compile(bits,source,headers,optimize=False):
    home,arch,rtc,jit,_ = _libraries()
    wide = (home/f"wide{bits}.cubin").read_bytes() if bits>64 else b""
    key = hashlib.sha256(f"nvrtc-13.5.79-r3:{optimize}:{arch}:{bits}\0".encode()+wide)
    for name,value in [("step.cu",source),*headers.items()]:
        key.update(name.encode()+b"\0"+value.encode()+b"\0")
    cache = Path(os.environ["LOCALAPPDATA"])/"U-CUDA/precision"
    cache.mkdir(parents=True,exist_ok=True)
    file = cache/(key.hexdigest()+".cubin")
    if file.is_file():
        return file.read_bytes()
    code = _nvrtc(rtc,arch,source,headers,bool(wide),optimize)
    if wide:
        code = _link(jit,arch,code,wide)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        output = Path(tmp)/"linked.cubin"
        output.write_bytes(code)
        try:
            output.rename(file)
        except FileExistsError:
            pass
    return code


def _cuda(fn,*args):
    rc=fn(*args)
    if rc:
        message=C.c_char_p()
        _libraries()[-1].cuGetErrorString(rc,ref(message))
        why=message.value.decode() if message.value else "unknown driver error"
        raise RuntimeError(f"{fn.__name__}: {why} ({rc})")


class Module:
    def __init__(self,bits,source,headers,adaptive,optimize=False,*,basins=False,entry=None):
        code=_compile(bits,source,headers,optimize)
        self.driver=d=_libraries()[-1]
        module, self.fn = P(),P()
        _cuda(d.cuModuleLoadData,ref(module),code)
        self.close=weakref.finalize(self,d.cuModuleUnload,module)
        self.close.atexit=False  # The primary context may already be gone at process exit.
        _cuda(d.cuModuleGetFunction,ref(self.fn),module,entry or (b"adaptive_run" if adaptive else b"fixed_run"))
        self.adaptive=adaptive
        self.workspace=0
        if adaptive or basins:
            ptr,size,n=P(),Size(),Size()
            symbol=b"adaptive_bytes" if adaptive else b"basin_bytes"
            _cuda(d.cuModuleGetGlobal_v2,ref(ptr),ref(size),module,symbol)
            runner.require(size.value==8,"Unexpected CUDA workspace layout")
            _cuda(d.cuMemcpyDtoH_v2,ref(n),ptr,size)
            self.workspace=n.value

    def run(self,inputs,args,lanes,out_bytes,stats_bytes,check=None,*,budget=0,pulse=None,
            steps=None,scratch_bytes=0,early_exit=False):
        d=self.driver
        with ExitStack() as stack:
            def alloc(n):
                ptr=P()
                _cuda(d.cuMemAlloc_v2,ref(ptr),Size(max(n,1)))
                stack.callback(d.cuMemFree_v2,ptr)
                return ptr

            def event():
                handle=P()
                _cuda(d.cuEventCreate,ref(handle),0)
                stack.callback(d.cuEventDestroy_v2,handle)
                return handle

            nstatus=lanes*(2 if self.adaptive else 1)
            seeds,output,status=alloc(len(inputs)),alloc(out_bytes),alloc(4*nstatus)
            _cuda(d.cuMemcpyHtoD_v2,seeds,inputs,Size(len(inputs)))
            params=[seeds,*args,output]
            if self.adaptive:
                stats=alloc(stats_bytes)
                params.extend((stats,status))
            else:
                if steps is None:
                    steps=args[2].value*args[3].value
                    if self.workspace: steps+=args[1].value  # fused basin transient
                begin,stop=I(0),I(min(budget or steps,steps))
                params[-1:]=[begin,stop,output,status]
            if self.workspace:
                work=alloc(lanes*self.workspace)
                _cuda(d.cuMemsetD8_v2,work,0,Size(lanes*self.workspace))
                params.append(work)
            if scratch_bytes:
                params.append(alloc(scratch_bytes))
            params.append(I(lanes))
            pointers=(P*len(params))(*(C.addressof(arg) for arg in params))
            start,end=event(),event()
            counts=(I*nstatus)()
            total=0.
            while True:
                if check: check()
                _cuda(d.cuEventRecord,start,None)
                _cuda(d.cuLaunchKernel,self.fn,(lanes+31)//32,1,1,32,1,1,0,None,pointers,None)
                _cuda(d.cuEventRecord,end,None)
                _cuda(d.cuEventSynchronize,end)
                ms=C.c_float()
                _cuda(d.cuEventElapsedTime,ref(ms),start,end)
                total+=ms.value
                if self.adaptive:
                    _cuda(d.cuMemcpyDtoH_v2,counts,status,Size(4*nstatus))
                    if pulse: pulse(ms.value,sum(counts[lanes:])/(1000000*lanes))
                    if -6 not in counts[:lanes]: break
                else:
                    if pulse: pulse(ms.value,stop.value/steps)
                    if stop.value==steps or (early_exit and begin.value%(8*budget)==0):
                        _cuda(d.cuMemcpyDtoH_v2,counts,status,Size(4*lanes))
                        if stop.value==steps or 0 not in counts: break
                    begin.value=stop.value
                    stop.value=min(steps,begin.value+budget)

            def copy(ptr,n):
                buf=C.create_string_buffer(n)
                _cuda(d.cuMemcpyDtoH_v2,buf,ptr,Size(n))
                return buf.raw

            return (counts[:lanes],copy(output,out_bytes),
                    copy(stats,stats_bytes) if stats_bytes else b"",total)
