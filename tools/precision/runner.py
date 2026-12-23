"""U-CUDA precision runner. The desktop passes only a new job directory."""
import ast
import csv
import ctypes as C
import functools
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import gmpy2 as g

F = g.mpfr
MODES = {"float":32, "double":64, "quad_mixed":128, "quad_full":128,
         "octuple_mixed":256, "octuple_full":256}
MODELS = {"decay":(0,2),"duffing":(1,2),"logistic":(2,1),"lorenz":(3,3),"custom":(4,0)}
SCHEMES = ("rk4","euler","midpoint","map","symplectic","euler_cromer","rk45","rk6")
LYAP = ("lle_1d","lle_2d","ls_1d","ls_2d","lyapclass_1d","lyapclass_2d")
COUPLED = ("network","neural","fastsync")
SINGLE = ("trajectory","phase","dft","metrics","order","performance","rqa")
METHODS = SINGLE + LYAP + COUPLED + ("bifurcation_1d","bifurcation_2d","basins","stability")
PARAMS = dict(h="0.01",x0="1",y0="0",z0="1",p="0.4",lo="-1.75",hi="1.75",
              lo2="-1.25",hi2="1.25",eps="1e-5",coupling="0.1")
INTS = dict(n=16,steps=128,transient=0,interval=8)
HEAD = ["i","j","x","y","value","aux","class","third"]
CB = C.CFUNCTYPE(C.c_int,C.c_int)
LIMIT = 1048576
DIGITS = {32:9,64:17,128:36,256:73}
FRAC = {32:23,64:52,128:112,256:236}
MAX_STEPS=16777216
MAX_ROWS=8388608
SEED=("x0","y0","z0","p","h","q")
NATIVE_MATH=("basins","order","order_2d","performance","stability","error_time")
NATIVE_METHODS=NATIVE_MATH+LYAP[:4]+("bifurcation_1d","bifurcation_2d","trajectory",
                                    "dft","metrics","metrics_2d","native_fastsync","network")
NATIVE_PARAMS=dict(q="0",duration="1",discard="0",period="1",vtr="0",maximum="0",mult1="1",mult2="0",
                   eps_dbscan="0.001",flo="0",fhi="10",k="1",r="-1")
SYNC_PARAMS=dict(window="50",fs_error_trs="1e-12",slave_x="0",slave_y="0",slave_z="0",
                 kf_x="0",kf_y="0",kf_z="0",kb_x="0",kb_y="0",kb_z="0")
NATIVE_KEYS=set("""native stride column axis axis2 log1 log2 peaks window nfreq flog
    feature1 feature2 snap endpoint errnorm errorder warmup repeats replicas refscheme substeps
    peak_delta peak_threshold peak_limit peak_interval peak_interp fp_eps minmax_interp_fixed
    iter_of_synchr pre_scaller error_estim err_var type_of_synch
    nodes edges normalize spread random_seed max_points laws""".split())

# Rational forms of kRK45A/B and kRK6A/B from libs/equations/src/codegen.cpp.
# Stage time comes first. The last row of each method contains its weights.
RK_TABLE="""
    1/5 1/5
    3/10 3/40 9/40
    4/5 44/45 -56/15 32/9
    8/9 19372/6561 -25360/2187 64448/6561 -212/729
    1 9017/3168 -355/33 46732/5247 49/176 -5103/18656
    0 35/384 0 500/1113 125/192 -2187/6784 11/84
    1/3 1/3
    2/3 0 2/3
    1/3 1/12 1/3 -1/12
    1/2 -1/16 9/8 -3/16 -3/8
    1/2 0 9/8 -3/8 -3/4 1/2
    1 9/44 -9/11 63/44 18/11 0 -16/11
    0 11/120 0 27/40 27/40 -4/15 -4/15 11/120
""".split()

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def parse(text):
    require(len(text)<=130 and re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,6})?",text),
            "Expected a finite decimal, got "+repr(text[:48]))
    value=F(text)
    require(g.is_finite(value),"Input overflow")
    require(value!=0 or not re.search("[1-9]",text.lower().split("e")[0]),"Input underflow")
    return value

def scalar(text):
    """Evaluate native decimal inputs at the selected precision, without eval or binary64."""
    try:return parse(text)
    except ValueError:pass
    require(0<len(text)<=1024,"Invalid numeric expression length")
    text=text.strip().replace("^","**").replace("−","-")
    # Match the native numeric fields, including SI suffixes and PI.
    powers={"f":-15,"p":-12,"n":-9,"u":-6,"µ":-6,"m":-3,"k":3,"M":6,"G":9,"T":12}
    def suffix(m):
        unit=m.group(2)
        exponent=6 if unit.lower()=="meg" else powers[unit]
        return "("+m.group(1)+("*" if exponent>0 else "/")+"1e"+str(abs(exponent))+")"
    text=re.sub(r"((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)((?i:meg)|[fpnuµmkMGT])\b",suffix,text)
    def value(node):
        if isinstance(node,ast.Name) and node.id.lower()=="pi":return g.const_pi()
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            return parse(ast.get_source_segment(text,node))
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):
            x=value(node.operand)
            return -x if isinstance(node.op,ast.USub) else x
        if isinstance(node,ast.BinOp):
            x,y=value(node.left),value(node.right)
            if isinstance(node.op,ast.Add):return x+y
            if isinstance(node.op,ast.Sub):return x-y
            if isinstance(node.op,ast.Mult):return x*y
            if isinstance(node.op,ast.Div):return x/y
            if isinstance(node.op,ast.Pow):return x**y
        raise ValueError("Numeric inputs support decimal literals, pi and + - * / ^")
    result=value(ast.parse(text,mode="eval").body)
    require(g.is_finite(result),"Nonfinite numeric expression")
    return result

def encoded(x,bits):
    """MPFR value rounded in the selected IEEE context -> little endian interchange bits."""
    require(g.is_finite(x),"Nonfinite input")
    f=FRAC[bits]
    sign=int(g.is_signed(x))<<(bits-1)
    if x==0: return sign.to_bytes(bits//8,"little")
    mant,ex=x.as_mantissa_exp()
    bias=(1<<(bits-f-2))-1
    shift=int(ex)+f+bias
    mant=abs(int(mant))
    if shift<=0: raw=mant>>(1-shift)
    else: raw=(shift<<f)+(mant-(1<<f))
    require(0<=raw<((2*bias+1)<<f),"Out-of-range binary value")
    return (raw|sign).to_bytes(bits//8,"little")

def decoded(data,bits,*,allow_nonfinite=False):
    x=int.from_bytes(data,"little")
    f=FRAC[bits]
    bias=(1<<(bits-f-2))-1
    exponent=(x>>f)&(2*bias+1)
    mant=x&((1<<f)-1)
    if exponent==2*bias+1:
        if not allow_nonfinite: raise ArithmeticError("Nonfinite GPU value. Check step, range and perturbation.")
        if mant: return F("nan")
        return F("-inf" if x>>(bits-1) else "inf")
    if exponent: mant|=1<<f
    value=g.mul_2exp(F(mant),max(exponent,1)-bias-f)
    return -value if x>>(bits-1) else value

@functools.lru_cache(maxsize=1)
def device():
    home=Path(getattr(sys,"_MEIPASS",Path(__file__).parent))
    if not getattr(sys,"frozen",False): home=Path(os.environ.get("PRECISION_DLL_ROOT",home))
    with os.add_dll_directory(str(home.resolve())):
        lib=C.CDLL(str((home/"precision_cuda.dll").resolve()),winmode=0x1100)
    buf=C.create_string_buffer(512)
    lib.probe.argtypes=[C.c_char_p,C.c_int]
    require(lib.probe(buf,len(buf))==0,"Device/toolchain check failed: "+buf.value.decode())
    lib.solve.argtypes=[C.c_int,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_int,
                        C.c_void_p,C.c_size_t,CB,C.POINTER(C.c_double),C.c_char_p,C.c_int]
    if hasattr(lib,"solve_native_v2"):
        lib.solve_native_v2.argtypes=lib.solve.argtypes+[C.c_void_p]
    return lib,buf.value.decode()

def expression(text,constants,native=False):
    """Postfix, one statement, no names/objects/code from the runtime environment."""
    require(0<len(text)<=(2048 if native else 384),"Invalid expression length")
    text=text.replace("^","**")
    if native:text=text.replace("−","-")
    codes=[]
    def emit(node):
        require(len(codes)<96,"Expression too large")
        if isinstance(node,ast.Name) and node.id in ("x","y","z","p","t"):
            codes.append("xyzpt".index(node.id)+1)
        elif native and isinstance(node,ast.Name) and node.id=="q":
            codes.append(-1)
        elif native and isinstance(node,ast.Name) and node.id=="pi":
            codes.append(10+len(constants))
            constants.append(g.const_pi())
        elif (native and isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
              and node.func.id in ("sqrt","abs") and len(node.args)==1 and not node.keywords):
            emit(node.args[0])
            codes.append(-2 if node.func.id=="sqrt" else -3)
        elif native and isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.UAdd):
            emit(node.operand)
        elif isinstance(node,ast.Constant) and type(node.value) in (int,float):
            codes.append(10+len(constants))
            constants.append(parse(ast.get_source_segment(text,node)))
        elif isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
            codes.append(12)
            emit(node.operand)
            codes.append(7)
        elif isinstance(node,ast.BinOp) and isinstance(node.op,ast.Pow):
            require(isinstance(node.right,ast.Constant) and type(node.right.value) is int
                    and 1<=node.right.value<=12,"Exponent must be an integer from 1 to 12")
            for j in range(node.right.value):
                emit(node.left)
                if j: codes.append(8)
        elif isinstance(node,ast.BinOp) and type(node.op) in (ast.Add,ast.Sub,ast.Mult,ast.Div):
            emit(node.left)
            emit(node.right)
            codes.append(6+(ast.Add,ast.Sub,ast.Mult,ast.Div).index(type(node.op)))
        else:
            names="x,y,z,p,q,t, pi, sqrt, abs" if native else "x,y,z,p,t"
            raise ValueError("Only "+names+", numeric constants and + - * / ^ are supported")
    emit(ast.parse(text,mode="eval").body)
    require(len(codes)<96,"Expression too large")
    return codes+[0]*(96-len(codes))

def read_job(folder):
    file=folder/"job.txt"
    size=file.stat().st_size
    require(size<=32*1024*1024,"Job file too large")
    job={}
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip(): continue
        key,sep,text=line.partition("=")
        require(sep and key not in job and key and "\0" not in text,"Bad or duplicate key")
        job[key]=text.strip()
    require(size<=16384 or (job.get("native")=="1" and (job.get("method")=="network" or job.get("vector")=="1")),"Job file too large")
    return job

class Problem:
    def __init__(self,job):
        self.native=job.get("native")=="1"
        sync=job.get("method")=="native_fastsync"
        params=PARAMS.copy()
        unknown=set(job)-set(PARAMS)-set(INTS)-{"model","method","mode","scheme","rhs_x","rhs_y","rhs_z"}
        if self.native:
            params.update(NATIVE_PARAMS)
            if job.get("method")=="basins":params["mult2"]="1"
            if sync:params.update(SYNC_PARAMS)
            unknown-=NATIVE_KEYS|set(params)
        require(not unknown,"Unknown fields "+str(unknown))
        self.job=dict(job)
        self.mode=job.get("mode","double")
        self.bits=MODES[self.mode]
        self.io=64 if self.mode.endswith("_mixed") else self.bits
        self.method=m=job.get("method","trajectory")
        self.model=model=job.get("model","custom" if self.native else "decay")
        if self.native:
            require(model=="custom" and m in NATIVE_METHODS,"Unsupported native method or model")
            require(self.io==self.bits,"Select full precision for a native run")
        else:require(m in METHODS and model in MODELS,"Unsupported method or model")
        self.kind,self.dims=MODELS[model]
        self.scheme=SCHEMES.index(job.get("scheme","map" if model=="logistic" else "rk4"))
        require(self.native or self.scheme<5,"Unknown comparison scheme")
        for k,default in INTS.items():
            value=int(job.get(k,default))
            minimum=0 if k=="transient" else 2 if k=="n" and not self.native else 1
            limit=LIMIT if k=="n" else MAX_STEPS if self.native else 65536
            require(minimum<=value<=limit,k+" out of range")
            setattr(self,k,value)
        self.ops=[]
        with g.ieee(self.io):
            number=scalar if self.native else parse
            self.inputs={k:number(job.get(k,d)) for k,d in params.items()}
            a=self.inputs
            self.constants=[a["eps"],a["coupling"],F(0)]
            if self.native:self.constants.append(a["maximum"])
            if self.scheme>=6 or (self.native and job.get("refscheme") in ("rk45","rk6")):
                self.constants.extend(F(g.mpq(x)) for x in RK_TABLE)
            if model=="custom":
                for axis in "xyz":
                    text=job.get("rhs_"+axis,"")
                    if text:
                        require(self.dims=="xyz".index(axis),"Supply consecutive RHS components")
                        if m!="network":self.ops+=expression(text,self.constants,self.native)
                        self.dims+=1
                require(self.dims,"Missing rhs_x")
                require(not any(self.dims<code<=3 for code in self.ops),"Equation references an undefined variable")
            if self.scheme==3 or (m=="stability" and not self.native): a["h"]=F(1)
        self.ops+=[0]*(288-len(self.ops))
        with g.ieee(self.bits):
            self.a={k:F(x) for k,x in self.inputs.items()}
            self.constants=[F(x) for x in self.constants]
        a=self.a
        require(a["h"]>0 and a["eps"]>0,"h and eps must be positive")
        self.ms=[]
        self.hash=hashlib.sha256()
        self.folder=None
        if self.native:
            with g.ieee(self.bits):self.configure_native()
            return
        require(model!="logistic" or self.scheme==3,"Logistic uses map")
        require(self.scheme!=3 or model in ("custom","logistic"),"Map requires discrete equations")
        require(self.scheme!=4 or model=="duffing","Symplectic step supports Duffing only")
        if m in COUPLED:
            require(model=="decay" and self.scheme<3,"Coupled pairs use the decay preset")
            self.kind=6 if m=="neural" else 5
        if m=="basins": require(model=="duffing","Basin classification requires Duffing")
        if m in ("order","performance","stability"):
            require(self.scheme<3 and model=="decay","Select decay and an explicit ODE scheme")
        if m in ("dft","rqa"): require(2<=self.steps<=512,"Use 2...512 samples")
        self.grid=m.endswith("_2d") or m in ("basins","stability")
        self.count=1 if m in SINGLE else self.n**2 if self.grid else self.n
        if m=="stability":
            self.kind,self.steps,self.transient=7,1,0
        self.series=m in ("phase","trajectory","metrics","dft","rqa","bifurcation_1d","bifurcation_2d")
        self.vectors=(1 if m.startswith("lle") else self.dims) if m in LYAP else 0
        self.blocks=(self.steps+self.interval-1)//self.interval
        self.width=self.vectors*self.blocks if self.vectors else self.dims*(self.steps if self.series else 1)
        require(self.count<=LIMIT and (m!="bifurcation_1d" or self.steps*self.n<=LIMIT),"Too many output rows")
        if self.count>1:
            require(a["lo"]<a["hi"] and (not self.grid or a["lo2"]<a["hi2"]),"Axis limits collapsed or reversed")

    def configure_native(self):
        m,a,j=self.method,self.a,self.job
        require(self.scheme!=4,"Choose an explicit ODE scheme or map")
        require(a["maximum"]>=0 and a["duration"]>0 and a["discard"]>=0,"Check duration, discard and maximum")
        self.kind=8
        self.column=int(j.get("column",0))
        combine=m in ("dft","bifurcation_1d","bifurcation_2d","metrics","metrics_2d","basins")
        require((-1 if combine else 0)<=self.column<self.dims,"Unknown output variable")
        self.stride=int(j.get("stride",1))
        require(1<=self.stride<=MAX_STEPS,"Invalid sampling stride")
        self.axis=j.get("axis","p")
        self.axis2=j.get("axis2","q")
        self.grid=m.endswith("_2d") or m in ("basins","stability")
        single=m in ("trajectory","error_time","native_fastsync","network")
        self.count=1 if single else self.n**2 if self.grid else self.n
        require(self.count<=MAX_ROWS,"More than 8388608 grid points")
        self.axes=() if single else (
            (self.axis,self.axis2) if self.grid else (self.axis,))
        require(len(self.axes)==len(set(self.axes)),"Select different axes")
        self.logs=(int(j.get("log1",0)),int(j.get("log2",0)))
        for i,key in enumerate(self.axes):
            require(key in SEED[:self.dims]+("p","q","h"),"Unknown axis "+key)
            log=self.logs[i]
            lo,hi=(a["lo2"],a["hi2"]) if i else (a["lo"],a["hi"])
            require(self.n==1 or lo<hi,"Axis limits collapsed or reversed")
            require(log in ((0,1,2) if m=="basins" else (0,1)),"Unknown axis scale")
            if log:require(lo>0,"Logarithmic axes require positive limits")
            if m=="basins" and log==1:require(self.n>=4 and self.n%2==0,"Symmetric log requires an even grid >= 4")
            if key=="h":
                require(lo>0 and self.scheme!=3 and m not in ("basins","stability"),"Invalid step sweep")
        self.vectors=(1 if m.startswith("lle") else self.dims) if m in LYAP else 0
        self.series=2 if m=="trajectory" else 1
        self.fixed_probe=m in ("metrics","metrics_2d") or (m=="bifurcation_2d" and j.get("peaks","1")=="1")
        one=m in ("bifurcation_1d","bifurcation_2d","dft") and not self.fixed_probe
        self.save_column=max(0,self.column) if one else -1
        self.combination=0
        if one and self.column==-1:
            self.combination=len(self.constants)
            self.constants.extend((g.const_pi(),g.exp(F(1))))
        self.nfreq=0
        if m=="dft":
            self.nfreq=int(j.get("nfreq",200))
            self.window=int(j.get("window",0))
            self.flog=int(j.get("flog",0))
            require(1<=self.nfreq<=16384 and self.nfreq*self.n<=MAX_ROWS,"Invalid DFT grid size")
            require(self.window in range(5) and self.flog in (0,1),"Invalid DFT window or frequency scale")
            require((self.nfreq==1 or a["flo"]<a["fhi"]) and (not self.flog or a["flo"]>0),"Check DFT frequency limits")
            self.frequencies=[self.node(a["flo"],a["fhi"],k,self.nfreq,self.flog) for k in range(self.nfreq)]
        if m.startswith("bifurcation"):
            require(j.get("peaks","0") in ("0","1"),"Invalid peak mode")
            require(a["eps_dbscan"]>0,"DBSCAN epsilon must be positive")
        if m in NATIVE_MATH and m!="basins":
            self.steps=self.interval=self.stride=1
            self.transient=0
            self.width=self.dims
        else:self.sampling(self.seed(0)[4])

    def sampling(self,h):
        a,j=self.a,self.job
        # Count whole steps in decimal arithmetic for textual inputs. E.g.
        # .3/.1 must take three steps, even in a binary format rounding down.
        def exact(text,rounded):
            try:return g.mpq(text)
            except ValueError:return g.mpq(rounded)
        step=g.mpq(h)
        for key in ("h","lo","hi","lo2","hi2"):
            if h==a[key] and self.scheme!=3:
                step=exact(j.get(key,PARAMS[key]),h)
                break
        def exact_input(name):
            default=NATIVE_PARAMS.get(name,SYNC_PARAMS.get(name))
            return exact(j.get(name,default),a[name])
        duration,discard=exact_input("duration"),exact_input("discard")
        self.steps=int(duration//step)
        self.transient=int(discard//step)
        if self.method in ("metrics","metrics_2d","bifurcation_1d","bifurcation_2d"):
            self.steps=int(-(-duration//(step*self.stride)))*self.stride
            if "h" in self.axes:self.transient=int(-(-discard//step))
        if self.method=="native_fastsync":self.window=int(exact_input("window")//step)
        self.interval=1
        self.warm_blocks=0
        if self.vectors:
            # LLE/LS use complete NT blocks, with the block and the initial
            # transient rounded to the closest step as in ucuda_steps_per_block.
            require(a["period"]>0 and a["vtr"]>=0,"Invalid Lyapunov period or warmup")
            period=exact_input("period")
            ratio=exact_input("vtr")/period
            require(ratio.denominator==1,"Vector warmup must be a multiple of the renormalization period")
            self.warm_blocks=int(ratio)
            self.interval=int((period+step/2)//step)
            self.transient=int((discard+step/2)//step)
            blocks=int(duration//period)
            require(blocks>0,"Duration must cover at least one renormalization period")
            self.steps=(blocks+self.warm_blocks)*self.interval
        require(1<=self.steps<=MAX_STEPS and 0<=self.transient<=MAX_STEPS,
                "Duration and discard must fit 16777216 steps each")
        require(1<=self.interval<=MAX_STEPS,"Renormalization period must cover 1 to 16777216 steps")
        require(self.stride<=self.steps or self.method in ("trajectory","network"),"Sampling stride exceeds duration")
        self.blocks=(self.steps+self.interval-1)//self.interval
        self.samples=1+(self.steps-1)//self.stride if self.series==2 else self.steps//self.stride
        if self.fixed_probe:
            # Two extra decimated states for the native fixed-point test,
            # excluded from both the peak stream and the exported samples.
            self.steps=(self.samples+2)*self.stride
            require(self.steps<=MAX_STEPS,"Too many steps for the fixed-point probe")
        if self.vectors:self.width=self.blocks*self.vectors
        elif self.nfreq:self.width=self.nfreq*2
        else:self.width=(self.samples+2*int(self.fixed_probe))*(self.dims if self.save_column<0 else 1)
        require(self.width*(self.bits//8)<=256*1024*1024,"Too many samples per trajectory. Increase stride.")
        if self.method=="trajectory":require(self.samples<=MAX_ROWS,"Too many trajectory rows")
        if self.method=="bifurcation_1d" and j.get("peaks")!="1" and "h" not in self.axes:
            require(self.n*self.samples<=MAX_ROWS,"Too many bifurcation rows. Increase stride.")

    @staticmethod
    def node(lo,hi,k,n,log):
        if not k:return lo
        if k==n-1:return hi
        if log:return g.exp10(g.log10(lo)+(g.log10(hi)-g.log10(lo))*k/(n-1))
        return lo+(hi-lo)*k/(n-1)

    def coords(self,index):
        a=self.a
        if self.native:
            def at(lo,hi,k,log):
                if self.method=="basins" and log==1:
                    mid=self.n//2
                    return (-1 if k<mid else 1)*self.node(lo,hi,mid-1-k if k<mid else k-mid,mid,1)
                return self.node(lo,hi,k,self.n,log)
            return (at(a["lo"],a["hi"],index%self.n,self.logs[0]) if self.axes else a["p"],
                    at(a["lo2"],a["hi2"],index//self.n,self.logs[1]) if self.grid else F(0))
        if self.count==1:return a["p"],a["x0"]
        i,j=index%self.n,index//self.n
        def grid(lo,hi,k):
            if k==self.n-1:return a[hi]
            return a[lo]+(a[hi]-a[lo])*k/(self.n-1)
        return grid("lo","hi",i),grid("lo2","hi2",j) if self.grid else a["x0"]

    def seed(self,index):
        a=self.a
        u,v=self.coords(index)
        if self.native:
            row=[a[name] for name in SEED]
            for name,value in zip(self.axes,(u,v)):row[SEED.index(name)]=value
            return tuple(row)
        if self.method=="basins":return u,v,a["z0"],a["p"],a["h"]
        return v,a["y0"],a["z0"],u,a["h"]

    def selected(self,data,column=None):
        if column is None:column=self.column
        if column>=0:return data[column::self.dims]
        weights=(F(1),g.const_pi(),g.exp(F(1)))
        return [sum((weights[k]*data[i+k] for k in range(self.dims)),F(0))
                for i in range(0,len(data),self.dims)]

    def phase_peaks(self,data,dt,progress):
        import native_math
        with (self.folder/"peaks.csv").open("x",newline="",encoding="utf-8") as file:
            writer=csv.writer(file,lineterminator="\n")
            writer.writerow(("column","time","peak","interval"))
            if self.job.get("peaks","1")=="0":return
            for col in range(self.dims+1):
                if not progress(0):raise RuntimeError("Cancelled")
                series=self.selected(data,col if col<self.dims else -1)
                peaks=native_math.peak_stream(series,dt,self.job,include_first=True)
                for index,(peak,interval,t) in enumerate(peaks):
                    if not index%512 and not progress(0):raise RuntimeError("Cancelled")
                    writer.writerow([col,fmt(t,self.io),fmt(peak,self.io),fmt(interval,self.io)])

    def gpu(self,seeds,progress=lambda i:1,first=0):
        lib,_=device()
        task=(C.c_int*296)(self.kind,self.scheme,self.dims,self.steps,self.transient,
                           int(self.series),self.vectors,self.interval,*self.ops)
        require(all(len(row)==(6 if self.native else 5) for row in seeds),"Invalid seed width")
        inputs=b"".join(encoded(v,self.bits) for row in seeds for v in row)
        coeff=b"".join(encoded(v,self.bits) for v in self.constants)
        solve=lib.solve
        options=()
        if self.native:
            require(hasattr(lib,"solve_native_v2"),"Update precision_cuda.dll for native calculations")
            solve=lib.solve_native_v2
            classify=self.method in ("basins","stability","order","order_2d","performance","metrics","metrics_2d")
            options=((C.c_int*7)(self.stride,self.save_column,self.nfreq,int(classify),
                                 first,int(self.method.startswith("lle")),self.combination),)
            if self.nfreq:coeff+=self.dft_coefficients(seeds[0][4])
        size=self.bits//8
        buf=C.create_string_buffer(size*self.width*len(seeds))
        err=C.create_string_buffer(512)
        elapsed=C.c_double()
        rc=solve(self.bits,task,len(seeds),inputs,coeff,len(coeff)//size,buf,len(buf),
                 CB(progress),C.byref(elapsed),err,len(err),*options)
        if rc:raise RuntimeError(err.value.decode(errors="replace"))
        self.ms.append(elapsed.value)
        raw=buf.raw
        self.hash.update(raw)
        return raw

    def unpack(self,raw,count,index):
        stride=self.vectors or (1 if self.native and self.save_column>=0 else self.dims)
        size=self.bits//8
        def one(k):
            off=((k//stride*count+index)*stride+k%stride)*size
            return decoded(raw[off:off+size],self.bits)
        return [one(k) for k in range(self.width)]

    def dft_coefficients(self,h):
        if getattr(self,"dft_h",None)==h:return self.dft_bytes
        # Match the four cosine-sum windows and unit-mean normalization of
        # cpu_build_window; compute all constants in the active IEEE context.
        n=self.samples
        require(3<=n<=1048576,"DFT requires 3 to 1048576 sampled values")
        require(n*self.nfreq<=536870912,"Reduce frequencies or increase stride")
        coeffs=("1 0 0 0",".5 .5 0 0",".53836 .46164 0 0",".42 .5 .08 0",
                ".35875 .48829 .14128 .01168")
        a,b,c,d=map(F,coeffs[self.window].split())
        two_pi=2*g.const_pi()
        gamma=two_pi/(n-1)
        def weight(i):
            x=g.cos(gamma*i)
            return a-b*x+c*(2*x*x-1)-d*((4*x*x-3)*x)
        if self.window:
            window=[weight(i) for i in range(n)]
            mean=sum(window,F(0))/n
            require(mean>0,"DFT window normalization failed")
            data=bytearray()
            for w in window:data.extend(encoded(w/mean,self.bits))
        else:data=bytearray(encoded(F(1),self.bits)*n)
        psi=two_pi*(h*self.stride)
        for start in range(0,n,1000):
            for f in self.frequencies:
                sine,cosine=g.sin_cos(psi*f*(start or 1))
                data.extend(encoded(cosine,self.bits))
                data.extend(encoded(sine,self.bits))
        self.dft_h,self.dft_bytes=h,bytes(data)
        return self.dft_bytes

    def native_batches(self,progress):
        first=0
        while first<self.count:
            varying_h="h" in self.axes
            if varying_h:self.sampling(self.seed(first)[4])
            # Device samples are wider than the final outputs for a DFT.
            width=max(self.width,self.samples) if self.nfreq else self.width
            limit=max(1,min(4096,8388608//(width*(self.bits//8))))
            if self.nfreq:limit=min(limit,max(1,16384//self.nfreq))
            if varying_h:limit=min(limit,1 if self.axis=="h" else self.n-first%self.n)
            count=min(limit,self.count-first)
            def update(percent):
                return progress((first*100+count*percent)//self.count)
            if not update(0):raise RuntimeError("Cancelled")
            seeds=[self.seed(i) for i in range(first,first+count)]
            raw=self.gpu(seeds,update,first)
            yield first,count,raw,seeds[0][4]
            first+=count

    def dft_rows(self,progress):
        # The device writes each frequency fastest over the current parameter
        # batch. Transpose the batches on disk to stream complete grid rows.
        size=self.bits//8
        length=self.n*self.nfreq*2*size
        with tempfile.TemporaryFile() as tmp:
            tmp.truncate(length)
            with mmap.mmap(tmp.fileno(),length) as matrix:
                for first,count,raw,_ in self.native_batches(lambda p:progress(90*p//100)):
                    span=count*2*size
                    for j in range(self.nfreq):
                        pos=(j*self.n+first)*2*size
                        matrix[pos:pos+span]=raw[j*span:(j+1)*span]
                for j,f in enumerate(self.frequencies):
                    if not progress(90+10*j//self.nfreq):raise RuntimeError("Cancelled")
                    for i in range(self.n):
                        pos=(j*self.n+i)*2*size
                        real=decoded(matrix[pos:pos+size],self.bits)
                        imag=decoded(matrix[pos+size:pos+2*size],self.bits)
                        yield i,j,self.coords(i)[0],f,g.hypot(real,imag),real,0,imag

    def bifurcation(self,xs,i,j,u,v,dt):
        import native_math
        z=F(0)
        if self.method=="bifurcation_1d":
            if self.job.get("peaks","0")=="0":
                for k,x in enumerate(xs):yield i,k,u,(k+1)*dt,x,z,0,z
                return
            k=-1
            for k,(x,delta,t) in enumerate(native_math.peak_stream(xs,dt,self.job)):
                yield i,k,u,t,x,delta,0,z
            if k<0:yield i,0,u,len(xs)*dt,xs[-1],z,-1,z
            return
        # Default 2-D DBSCAN is one-dimensional; a gap >= eps splits
        # connected components, including the case of exact equality.
        a=self.a
        eps=a["eps_dbscan"]
        if self.job.get("peaks","1")=="0":
            features=[(a["mult1"]*x,z,1) for x in xs]
        else:
            d=self.dims
            delta=sum((abs(xs[k]-xs[k-d]) for k in range(-d,0)),F(0))
            xs=self.selected(xs[:-2*d])
            if delta<scalar(self.job.get("fp_eps","1e-6")):
                yield i,j,u,v,F(-1),xs[-1],-1,z
                return
            features=[(a["mult1"]*x,a["mult2"]*dt_peak,1)
                      for x,dt_peak,_ in native_math.peak_stream(xs,dt,self.job)]
        if not a["mult1"] or not a["mult2"] or not self.fixed_probe:
            axis=int(self.fixed_probe and a["mult2"]!=0)
            values=sorted(p[axis] for p in features)
            clusters=int(bool(values))+sum(y-x>=eps for x,y in zip(values,values[1:]))
        else:clusters=max(native_math.cluster(features,eps,strict=True),default=0)
        yield i,j,u,v,F(clusters),xs[-1],clusters,z

    def native_rows(self,progress):
        from contextlib import ExitStack
        m=self.method
        if m=="dft":
            yield from self.dft_rows(progress)
            return
        with ExitStack() as stack:
            metrics=full=None
            if m in ("metrics","metrics_2d"):
                import native_metrics
                if self.folder:
                    out=stack.enter_context((self.folder/"metrics.csv").open("x",newline="",encoding="utf-8"))
                    metrics=csv.writer(out,lineterminator="\n")
                    metrics.writerow(native_metrics.HEAD)
                    combined=stack.enter_context((self.folder/"metrics_full.csv").open("x",newline="",encoding="utf-8"))
                    full=csv.writer(combined,lineterminator="\n")
                    full.writerow(HEAD[:4]+native_metrics.HEAD)
            for first,count,raw,h in self.native_batches(progress):
                for k in range(count):
                    idx=first+k
                    if k%128==0 and not progress(idx*100//self.count):raise RuntimeError("Cancelled")
                    i,j=idx%self.n,idx//self.n
                    u,v=self.coords(idx)
                    if self.vectors:
                        yield from self.values(raw,count,k,idx)
                        continue
                    if m in ("metrics","metrics_2d"):
                        try:data=self.unpack(raw,count,k)
                        except ArithmeticError:values,regime=[F("nan")]*14,0
                        else:values,regime=native_metrics.calculate(self,data,h)
                        require(len(values)==14,"Invalid metric count")
                        if metrics:
                            fields=["nan" if g.is_nan(x) else fmt(x,self.io) for x in values]
                            metrics.writerow(fields)
                            full.writerow([i,j,fmt(u,self.io),fmt(v,self.io)]+fields)
                        if not regime:yield i,j,u,v,F(0),F(0),0,F(0)
                        else:yield i,j,u,v,values[3],values[1],regime,values[0]
                        continue
                    data=self.unpack(raw,count,k)
                    dt=h*self.stride
                    if m=="trajectory":
                        if self.folder and "peak_delta" in self.job:self.phase_peaks(data,dt,progress)
                        for t in range(self.samples):
                            x,y,z=(data[t*self.dims:(t+1)*self.dims]+[F(0),F(0)])[:3]
                            yield t,0,t*dt,y,x,y,0,z
                    elif m.startswith("bifurcation"):
                        yield from self.bifurcation(data,i,j,u,v,dt)
                    else:raise ValueError("Missing native method")

    def values(self,raw,amount,k,index):
        m,a=self.method,self.a
        u,v=self.coords(index)
        z=F(0)
        data=self.unpack(raw,amount,k)
        d=self.dims
        i,j=index%self.n,index//self.n
        if self.vectors:
            if self.native:
                duration=(self.steps-self.warm_blocks*self.interval)*self.seed(index)[4]
                data=data[self.warm_blocks*self.vectors:]
            else:duration=self.steps*(F(1) if self.scheme==3 else a["h"])
            vals=[]
            for column in range(self.vectors):
                ratios=data[column::self.vectors]
                require(min(ratios)>0,"Degenerate perturbation. Adjust eps or interval.")
                vals.append(sum((g.log(r) for r in ratios),F(0))/duration)
            vals+=[z]*(3-len(vals))
            cls=sum(x>0 for x in vals) if m.startswith("lyapclass") else 0
            yield i,j,u,v,vals[0],vals[1],cls,vals[2]
        elif m in ("trajectory","phase","bifurcation_1d"):
            for t in range(self.steps):
                x,y,w=(data[d*t:d*t+d]+[z,z])[:3]
                timepoint=(t+1+self.transient)*(F(1) if self.scheme==3 else a["h"])
                if m=="bifurcation_1d":yield i,t,u,timepoint,x,y,0,w
                else:yield t,0,(x if m=="phase" else timepoint),y,x,y,0,w
        elif m=="bifurcation_2d":
            xs=data[::d]
            peaks=sum(l<c and c>=r for l,c,r in zip(xs,xs[1:],xs[2:]))
            yield i,j,u,v,F(peaks),xs[-1],peaks,z
        elif m=="basins":
            x,y=data
            energy=y*y/2+x**4/4-x*x/2
            label=(1 if x>0 else -1) if energy<0 and abs(x)>a["eps"] else 0
            yield i,j,u,v,x,y,label,energy
        elif m=="metrics":
            xs=data[::d]
            yield 0,0,u,v,sum(xs,F(0))/len(xs),min(xs),0,max(xs)
        elif m=="dft":
            xs=data[::d]
            n=len(xs)
            twiddle=[g.sin_cos(-2*g.const_pi()*k/n) for k in range(n)]
            for k in range(n//2+1):
                real,imag=F(0),F(0)
                for t,x in enumerate(xs):
                    sine,cosine=twiddle[(k*t)%n]
                    real+=x*cosine
                    imag+=x*sine
                yield k,0,F(k)/(n*(F(1) if self.scheme==3 else a["h"])),z,g.hypot(real,imag)/n,real/n,0,imag/n
        elif m=="rqa":
            for y in range(self.steps):
                for x in range(self.steps):
                    dist=g.sqrt(sum((data[x*d+l]-data[y*d+l])**2 for l in range(d)))
                    near=int(dist<=a["eps"])
                    yield x,y,F(x),F(y),F(near),dist,near,z
        elif m=="stability":
            rho=g.hypot(*data)
            yield i,j,u,v,rho,data[0],int(rho<=1),data[1]
        elif m in COUPLED:
            x,y=data
            delta=abs(x-y)
            yield i,0,u,v,(delta if m=="fastsync" else x),(x if m=="fastsync" else y),int(delta<a["eps"]),delta
        else: raise ValueError("Missing method")

    def rows(self,progress):
        m,a=self.method,self.a
        if self.native:
            if m in NATIVE_MATH:
                import native_math
                yield from native_math.rows(self,progress)
            elif m=="native_fastsync":
                import native_sync
                yield from native_sync.rows(self,progress)
            elif m=="network":
                import native_network
                yield from native_network.rows(self,progress,scalar)
            else:yield from self.native_rows(progress)
            return
        if m in ("order","performance"):
            original=self.steps
            require(self.transient==0 and original<=16384,"Order requires transient=0 and steps<=16384")
            require(a["p"]!=0 and a["x0"]!=0,"Choose nonzero initial value and p")
            with g.context(precision=768):
                exponent=-a["p"]*a["h"]*original
                exact=a["x0"]*g.exp(exponent)
                # Keep the small change even if exp(exponent) itself rounds to one.
                change=a["x0"]*g.expm1(exponent) if abs(exponent)<1 else None
                require(g.is_finite(exact) and exact!=0,"Analytic solution outside reference range")
            previous=None
            try:
                for k in (1,2,4):
                    self.steps=k*original
                    step=a["h"]/k
                    require(step>0,"Step halving underflow")
                    seed=(*self.seed(0)[:4],step)
                    if m=="performance": self.gpu([seed],progress)
                    before=len(self.ms)
                    raw=self.gpu([seed],progress)
                    x=self.unpack(raw,1,0)[0]
                    with g.context(precision=768):
                        e=abs(x-exact) if change is None else abs((x-a["x0"])-change)
                        order=g.log2(previous/e) if previous and e else F(0)
                    if m=="performance":
                        for _ in range(4): self.gpu([seed],progress)
                        median=sorted(self.ms[before:])[2]
                        yield k.bit_length()-1,0,step,F(self.steps),F(median),e,0,x
                    else:
                        yield k.bit_length()-1,0,step,F(self.steps),e,order,int(previous is not None and previous!=0 and e!=0),x
                    previous=e
            finally:self.steps=original
            return
        batch=max(1,min(16384,8388608//(self.width*(self.bits//8))))
        if self.kind==4 and self.bits>=128:batch=min(batch,1024)
        for start in range(0,self.count,batch):
            count=min(batch,self.count-start)
            if not progress(start*100//self.count): raise RuntimeError("Cancelled")
            def update(percent):
                return progress((start*100+count*percent)//self.count)
            seeds=[self.seed(i) for i in range(start,start+count)]
            if m=="stability":
                seeds=[(F(1),F(0),y,x,F(1)) for y,_,_,x,_ in seeds]
            raw=self.gpu(seeds,update)
            for k in range(count):
                yield from self.values(raw,count,k,start+k)

def fmt(value,bits):
    with g.ieee(bits):
        x=F(value)
        require(g.is_finite(x),"Output outside selected range")
        return format(x,"."+str(DIGITS[bits])+"g")

def format_row(row,bits,network=False):
    return [str(x) if i in (0,1,6) else "nan" if network and i in (4,5,7) and g.is_nan(x)
            else fmt(x,bits) for i,x in enumerate(row)]

def diff(left,right,progress):
    left,right=Path(left),Path(right)
    def meta(path):
        m=json.loads((path/"meta.json").read_text(encoding="utf-8"))
        require(isinstance(m,dict) and m.get("complete") is True and
                isinstance(m.get("config"),dict) and m["config"].get("method"),"Incomplete input")
        require(type(m.get("rows")) is int and 0<m["rows"]<=MAX_ROWS,"Invalid input row count")
        require(type(m.get("io_bits")) is int and m["io_bits"] in DIGITS,"Invalid input precision")
        return m
    ml,mr=meta(left),meta(right)
    require(ml["rows"]==mr["rows"],"Input row counts differ")
    def comparable(m):
        return {k:v for k,v in m["config"].items() if k!="mode"}
    require(comparable(ml)==comparable(mr),"Inputs differ. Use identical input text and settings.")
    basins=ml["config"]["method"]=="basins"
    from itertools import zip_longest
    with (left/"result.csv").open(encoding="utf8") as l,(right/"result.csv").open(encoding="utf8") as r:
        aa,bb=csv.reader(l),csv.reader(r)
        require(next(aa,None)==next(bb,None)==HEAD,"Missing or incompatible result header")
        count=0
        for a,b in zip_longest(aa,bb):
            require(count<ml["rows"],"Too many input rows")
            require(a and b and len(a)==len(b)==8 and a[:2]==b[:2],"Grid index mismatch")
            if count%256==0 and not progress(count*100//ml["rows"]):raise RuntimeError("Cancelled")
            count+=1
            ca,cb=int(a[6]),int(b[6])
            cls=-1 if basins and (ca==0 or cb==0) else int(ca!=cb)
            # Restore exact stored binary values before subtraction, not their displayed decimal digits.
            with g.ieee(ml["io_bits"]):
                va=[F(a[k]) for k in (2,3,4,5,7)]
            with g.ieee(mr["io_bits"]):
                vb=[F(b[k]) for k in (2,3,4,5,7)]
            yield (int(a[0]),int(a[1]),va[0],va[1],va[2]-vb[2],
                   va[3]-vb[3],cls,va[4]-vb[4])
        require(count==ml["rows"],"Short input")

class Progress:
    """Cooperative worker control. Only acknowledge pauses outside running kernels."""
    def __init__(self, folder):
        self.folder = folder
        self.last = -1
        self.paused = self.stamp = 0.
        self.origin = self.anchor = None
        self.stage = ""
        self.cancelled = False
        self.report(0, "preparing")

    def __call__(self, percent):
        return self.report(percent, "working" if percent > self.last else self.stage)

    def report(self, percent, stage):
        now = time.perf_counter()
        if self.cancelled:
            return 0
        if now-self.stamp < .04 and stage==self.stage and percent<99:
            return 1
        root = self.folder
        self.stamp = now
        if (root/"cancel").exists():
            self.cancelled = True
            return 0
        pause = root/"pause"
        if pause.exists():
            ack = root/"paused"
            try:
                ack.touch()
                while True:
                    try:
                        pause.stat()
                    except FileNotFoundError:
                        break
                    except PermissionError:
                        pass  # Pending Windows deletion. Wait until the marker is gone.
                    if (root/"cancel").exists():
                        self.cancelled = True
                        return 0
                    time.sleep(.04)
            finally:
                ack.unlink(missing_ok=True)
                before,now = now,time.perf_counter()
                self.paused += now-before
        percent = min(99.99,max(self.last,float(percent)))
        if percent==self.last and stage==self.stage:
            return 1
        active = now-self.paused
        if stage=="compiling":
            self.origin = None
        elif stage=="restored":
            self.origin,self.anchor = active,percent
        elif self.origin is None and stage!="preparing":
            self.origin,self.anchor = active,self.last if self.last>=0 else 0
        eta = -1
        if self.origin is not None and percent > self.anchor and active-self.origin >= .35:
            eta = min(1e10,(active-self.origin)*(100-percent)/(percent-self.anchor))
        self.stage,self.last = stage,percent
        try:
            # Keep the original one-integer protocol for older clients.
            (root/"progress.txt").write_text(str(int(percent)),encoding="ascii")
            (root/"status.tmp").write_text(f"{percent:.7f} {eta:.3f} {stage}",encoding="ascii")
            (root/"status.tmp").replace(root/"status.txt")
        except PermissionError:
            pass  # The desktop may briefly have a file open for reading.
        return 1


def execute(folder, *, compiled_krs=False):
    folder=Path(folder)
    job=read_job(folder)
    require(not any((folder/f).exists() for f in ("result.csv","meta.json","result.part","error.txt")),"Use a new job folder")
    compare=job.get("method")=="compare"
    vector=job.get("vector")=="1"
    if vector:
        # The desktop supplies trusted local KRS bodies through a separate invocation.
        # MCP comparison tasks, saved comparisons and untrusted formulas cannot opt in via job.txt.
        require(compiled_krs and not compare and job.get("native")=="1","Compiled KRS requires a desktop analysis")
        from vector_problem import VectorProblem
        pb=VectorProblem(job,folder)
    else:
        require(not compiled_krs,"Missing vector job")
        pb=None if compare else Problem(job)
    bits=256 if compare else pb.bits
    io=256 if compare else pb.io
    if pb:pb.folder=folder
    if compare:
        env="MPFR"
    elif vector:
        env="CUDA "+device()[1] if pb.cuda else "CPU MPFR"
    else:
        env="CPU MPFR" if pb.native and pb.method in ("native_fastsync","network") else device()[1]
    start=time.perf_counter()
    progress=Progress(folder)
    with g.ieee(bits):
        count=0
        with (folder/"result.part").open("x",newline="",encoding="utf-8") as out:
            w=csv.writer(out,lineterminator="\n")
            w.writerow(HEAD)
            rows=diff(job["left"],job["right"],progress) if compare else pb.rows(progress)
            if not compare and not pb.native and pb.method=="bifurcation_1d":
                rows=sorted(rows,key=lambda a:(a[1],a[0]))
            for row in rows:
                if pb and pb.native:require(count<MAX_ROWS,"More than 8388608 output rows")
                if count%512==0 and not progress(0):raise RuntimeError("Cancelled")
                allow_nan = pb and pb.native and (pb.method=="network" or
                                                    pb.method=="native_fastsync" and pb.grid)
                w.writerow(format_row(row,io,allow_nan))
                count+=1
        require(count>0,"Empty result")
        if not progress.report(99.99,"saving"):raise RuntimeError("Cancelled")
        elapsed=1000*(time.perf_counter()-start-progress.paused)
        cfg=job if compare else {**PARAMS,**{k:str(v) for k,v in INTS.items()},
            "method":pb.method,"model":pb.model,"scheme":pb.scheme if vector else SCHEMES[pb.scheme],"mode":pb.mode,**job}
        meta=dict(config=cfg,device=env,rows=count,complete=True,mpfr=g.mpfr_version(),
                  gpu_ms=0 if compare else sum(pb.ms),wall_ms=elapsed,paused_ms=progress.paused*1000,
                  bits=bits,io_bits=io,raw_gpu_sha256=None if compare or not pb.ms else pb.hash.hexdigest())
        if not compare:
            meta["effective_steps"]=pb.steps
            meta["effective_transient"]=pb.transient
            meta["loaded"]={k:fmt(x,bits) for k,x in pb.a.items()}
            meta["kernel_ms"]=pb.ms
        if vector and pb.checkpoint:
            meta["recovered_points"]=pb.recovered
            if pb.recovered:
                meta["raw_gpu_sha256"]=None  # GPU telemetry covers only newly computed lanes.
        (folder/"result.part").rename(folder/"result.csv")
        (folder/"meta.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
        if vector and pb.checkpoint: pb.checkpoint.finish()
        try:(folder/"progress.txt").write_text("100",encoding="ascii")
        except PermissionError:pass
        return meta

if __name__=="__main__":
    compiled=len(sys.argv)==3 and sys.argv[2]=="--compiled-krs"
    if len(sys.argv)!=2 and not compiled:sys.exit(2)
    root=Path(sys.argv[1]).resolve(strict=True)
    try: execute(root,compiled_krs=compiled)
    except Exception as exc:
        try:
            with (root/"error.txt").open("x",encoding="utf-8") as f:f.write(str(exc))
        except OSError:pass
        print(str(exc),file=sys.stderr)
        sys.exit(1)
