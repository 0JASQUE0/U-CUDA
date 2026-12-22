"""Runtime for locally generated U-CUDA KRS bodies and dynamically sized states."""
import csv
import ctypes as C
import hashlib
from pathlib import Path
import weakref

import gmpy2 as g

import runner
from runner import F, MAX_ROWS, MAX_STEPS, fmt, require, scalar

_EMIT = C.CFUNCTYPE(C.c_int, C.c_char_p, C.c_void_p, C.c_int)


def _source(folder, key):
    # The desktop supplies fixed filenames, never a path from a numeric setting.
    file = folder / (key+".cpp")
    require(file.is_file() and not file.is_symlink() and file.stat().st_size <= 64*1024*1024,
            "Missing or oversized local KRS source: "+key)
    return file.read_text(encoding="utf-8")


class VectorProblem:
    native = True
    model = "custom"
    scalar = staticmethod(scalar)
    node = staticmethod(runner.Problem.node)
    def coords(self,index):
        return runner.Problem.coords(self,self.n-1-index if self.reverse else index)

    def __init__(self, job, folder):
        self.job = j = job
        self.folder = Path(folder)
        self.mode = j["mode"]
        require(self.mode in ("float", "double", "quad_full", "octuple_full"), "Invalid arithmetic")
        self.bits = self.io = runner.MODES[self.mode]
        self.method = j["method"]
        self.carry = j.get("continuation")=="1" and self.method!="trajectory"
        self.reverse = self.carry and j.get("reverse")=="1"
        self.scheme = j["scheme"]
        self.cuda = j.get("backend") == "cuda"
        require(self.method in runner.NATIVE_METHODS, "Unknown vector task")
        self.ms = []
        self.hash = hashlib.sha256()
        self._kernels = {}
        self.progress = lambda _: 1
        self._warming = False
        self._settings = []
        self._stats = self.checkpoint = None
        self.recovered = 0
        self.dims = int(j["dims"])
        self.extra = int(j.get("extra_x", 0))
        self.dae_nx = int(j.get("dae_nx", -1))
        self.lyap_dim = self.dae_nx if self.dae_nx > 0 else self.dims
        self.nparams = int(j["nparams"])
        self.adaptive = j.get("adaptive") == "1"
        self.raw_nodes = self.adaptive and j.get("raw_nodes") == "1"
        self.max_points = int(j.get("max_points") or 1000000) if self.raw_nodes or self.method=="network" else MAX_ROWS
        self.order = int(j.get("order", 0))
        self.column = int(j.get("column", 0))
        self.stride = int(j.get("stride", 1))
        self.n = int(j.get("n", 1))
        require(0 < self.dims <= self.dims+self.extra <= MAX_ROWS and 0 <= self.nparams <= MAX_ROWS,
                "Invalid state or parameter width")
        require(-1 <= self.dae_nx <= self.dims,"Invalid differential block size")
        require(0 < self.n <= MAX_ROWS and 0 < self.stride <= MAX_STEPS and self.max_points > 0,
                "Invalid grid, sampling stride or output limit")
        require(-1 <= self.column < self.dims, "Signal index out of range")
        self.fixed_probe = self.method in ("metrics", "metrics_2d") or (
            self.method == "bifurcation_2d" and j.get("peaks","1") == "1")
        self.grid = (self.method.endswith("_2d") or self.method in ("basins","stability")
                     or self.method=="native_fastsync" and j.get("sync_grid")=="1")
        self.axes = [j[key] for key in ("axis","axis2") if key in j]
        self.count = self.n**2 if self.grid else self.n if self.axes else 1
        self.logs = [int(j.get("log1", 0)), int(j.get("log2", 0))]
        require(self.count <= MAX_ROWS and len(self.axes) == len(set(self.axes)),
                "Grid too large or duplicated axes")
        require(not self.grid or len(self.axes) == 2, "Two axes are required")
        with g.ieee(self.bits):
            defaults = {**runner.PARAMS, **runner.NATIVE_PARAMS, "symmetry":".5",
                        "cd_fp_iters":"4", "newton_tol":"1e-10", "newton_max_iters":"8", "newton_full":"0"}
            if self.method=="native_fastsync":
                defaults.update(runner.SYNC_PARAMS)
                for k in range(self.dims):
                    for key in ("slave_", "kf_", "kb_"):
                        defaults[key+str(k)] = "0"
            a = self.a = {key:scalar(j.get(key) or default) for key,default in defaults.items()}
            for key in ("cd_fp_iters","newton_max_iters"):
                require(1<=a[key]<=MAX_STEPS and g.is_integer(a[key]), key+" must be a positive integer")
            require(a["newton_tol"]>0 and a["maximum"]>=0,"Invalid Newton tolerance or divergence bound")
            self.initial = tuple(scalar(j.get("x"+str(i),"0")) for i in range(self.dims))
            self.start_time = scalar(j.get("start_time","0"))
            self.observables = int(j.get("observables",0))
            require(0<=self.observables<=MAX_ROWS-self.dims,"Invalid observable count")
            self.params = tuple(scalar(j.get("p"+str(i),"0")) for i in range(self.nparams))
            a.update({"x"+str(i):x for i,x in enumerate(self.initial)})
            a.update({"p"+str(i):x for i,x in enumerate(self.params)})
            self.symmetry = a["symmetry"]
            require(a["h"] > 0 and a["duration"] > 0 and a["discard"] >= 0, "Invalid integration interval")
            for i,axis in enumerate(self.axes):
                s = "2" if i else ""
                lo,hi = a["lo"+s],a["hi"+s]
                require(self.n == 1 or lo != hi, "Grid endpoints collapse in this precision")
                require(not self.logs[i] or (lo>0 and (self.n==1 or hi>0)), "Logarithmic axes require positive limits")
                if self.method=="basins" and self.logs[i]==1:
                    require(self.n>=4 and self.n%2==0,"Symmetric log requires an even grid >= 4")
                if axis=="h": require(min(lo,hi)>0, "Steps must be positive")
                elif axis in ("p","q") and self.method=="stability": pass
                elif axis=="symmetry": pass
                elif axis.startswith("ad"):
                    require(self.adaptive and axis[2:].isdigit() and int(axis[2:]) in (2,3,4,*range(10,22)),
                            "Unknown adaptive sweep axis")
                else:
                    require(axis[:1] in ("x","p") and axis[1:].isdigit() and
                            int(axis[1:]) < (self.dims if axis[0]=="x" else self.nparams), "Invalid state or parameter index")
            self.steps = self.ratio(a["duration"],a["h"])
            self.transient = self.ratio(a["discard"],a["h"])
            self.window = self.ratio(a["window"],a["h"]) if self.method=="native_fastsync" else 0
            self.nfreq = 0
            if self.method=="dft":
                self.window = int(j.get("window",0))
                self.nfreq = int(j["nfreq"])
                self.flog = int(j.get("flog",0))
                require(self.window in range(5) and 1 <= self.nfreq <= 16384 and self.nfreq*self.n<=MAX_ROWS,
                        "Invalid DFT grid or window")
                require(not self.flog or (a["flo"]>0 and (self.nfreq==1 or a["fhi"]>0)), "Positive frequencies required")
                self.frequencies = [self.node(a["flo"],a["fhi"],k,self.nfreq,self.flog)
                                    for k in range(self.nfreq)]

    def ratio(self, duration, h):
        # Use the entered decimal at exact step boundaries, as for the CUDA worker.
        def exact(value, fields):
            for key in fields:
                if key in self.job and value==self.a.get(key):
                    try: return g.mpq(self.job[key])
                    except ValueError: pass
            return g.mpq(value)
        top=exact(duration,("duration","discard","window","period","vtr"))
        bottom=exact(h,("h","lo","hi","lo2","hi2","period"))
        n=int(top//bottom)
        # Derived durations (e.g. h * (count + probes)) are rounded once.
        if top==g.mpq(duration) and duration and top < (n+1)*bottom:
            delta = abs(duration-(n+1)*h)
            if delta<=g.mul_2exp(abs(duration),1-g.get_context().precision): n+=1
        return n

    def fmt(self,x):
        return fmt(x,self.io)

    def seed(self,index):
        ic, params, h = list(self.initial), list(self.params), self.a["h"]
        self._settings = []
        self.symmetry = self.a["symmetry"]
        for axis,value in zip(self.axes,self.coords(index)):
            if axis=="h": h=value
            elif axis=="symmetry": self.symmetry=value
            elif axis.startswith("ad"): self._settings.append((int(axis[2:]),value))
            elif axis in ("p","q") and self.method=="stability": pass
            elif axis.startswith("p"): params[int(axis[1:])]=value
            elif axis.startswith("x"): ic[int(axis[1:])]=value
            else: raise ValueError("Invalid sweep axis: "+axis)
        return tuple(ic),tuple(params),h

    def selected(self,data,column=None):
        k = self.column if column is None else column
        if k>=0: return data[k::self.dims]
        weights=(F(1),g.const_pi(),g.exp(F(1)))[:self.dims]
        return [sum((w*data[i+j] for j,w in enumerate(weights)),F(0))
                for i in range(0,len(data),self.dims)]

    def _values(self, params, symmetry=None):
        require(len(params)==self.nparams, "Wrong KRS parameter count")
        return (self.symmetry if symmetry is None else symmetry,*params,
                *(self.a[x] for x in ("cd_fp_iters","newton_tol","newton_max_iters","newton_full")))

    def _kernel(self, reference=False, *, basins=False):
        key="basins" if basins else reference
        if key not in self._kernels:
            if self.cuda:
                from cuda_step import CudaStep as Step
            else:
                from compiled_step import CompiledStep as Step
            prefix = "ref_" if reference else ""
            body = _source(self.folder,prefix+"body")
            extra = ""
            if self.job.get(prefix+"adaptive")=="1":
                if self.method in runner.LYAP and not reference:
                    count = self.lyap_dim if self.method.startswith("ls") else 1
                    extra = "#define UCUDA_AD_LYAPUNOV\n#define VECTOR_LYAP_COUNT "+str(count)+"\n"
                    if not self.cuda:
                        extra += "static int atomicAdd(int* p,int d){int old=*p;*p+=d;return old;}\n"
                extra += _source(self.folder,prefix+"adaptive_source")+"\n"
                if not self.cuda:
                    extra += (Path(__file__).parent/"vector_driver.hpp").read_text(encoding="utf-8")
            self._report(0,"compiling")
            options = {}
            if basins:
                options["basins"] = self
            workload=(self.steps+self.transient)*self.count
            if self.method=="performance":
                workload*=int(self.job.get("replicas","1"))
            if self.cuda and not extra and len(body)<16384 and (
                    workload>=50000 or (self.bits>=128 and len(body)<4096
                                        and (workload>=128 or self.method=="error_time"))):
                options["optimize"] = True
            kernel = Step(self.bits,self.dims+int(self.job.get(prefix+"extra_x",0)),body,extra_source=extra,**options)
            if self.cuda:
                kernel.ms = self.ms
                kernel.hash = self.hash
                # Do not keep the CUDA module alive until driver shutdown.
                owner = weakref.proxy(self)
                kernel.check = lambda: owner._check()
            self._kernels[key] = kernel
            self._report(0,"integrating")
        return self._kernels[key]

    def _report(self, percent, stage):
        report = getattr(self.progress,"report",None)
        if report and not report(percent,stage):
            raise RuntimeError("Cancelled")

    def _interval(self, kernel, start, end, stage="integrating"):
        if self.cuda and hasattr(self.progress,"report"):
            owner = weakref.proxy(self)
            kernel.progress = lambda f: owner._report(start+(end-start)*f,stage)

    def _check(self):
        if not self.progress(0):
            raise RuntimeError("Cancelled")

    def _adaptive_inputs(self, state, params, t, duration, discard, h, reference=False):
        axes = ([] if reference else self._settings) + [(0,F(0))]*2
        a = self._values(params)
        extra = int(self.job.get("ref_extra_x" if reference else "extra_x",0))
        inputs = (*state,*([F(0)]*extra),*a,F(t),F(duration),F(discard),F(h),axes[0][1],axes[1][1],self.a["maximum"])
        return inputs,len(a),axes[0][0],axes[1][0]

    def _cuda_adaptive_output(self, result, kind, count, limit):
        output, stats = result
        require(len(output)<=limit, "Too many adaptive nodes. Increase decimation or the output limit.")
        require(kind==1 or len(output)==count, "Adaptive solver missed output samples")
        d = self.dims if kind!=3 else self.lyap_dim if self.method.startswith("ls") else 1
        rows = []
        for i,(time,state) in enumerate(output):
            if i and not i%512: self._check()
            require(len(state)>=d, "Incomplete adaptive state")
            row = tuple(state[:d])
            if not g.is_finite(time) or not all(map(g.is_finite,row)):
                raise ArithmeticError("Nonfinite state")
            rows.append((time,row))
        if kind!=2: self._record_stats(stats)
        return rows

    def _record_stats(self,stats):
        require(len(stats)==7, "Missing adaptive step statistics")
        # Keep the same decimal integer fields as the CPU callback.
        self.last_stats = (*map(int,stats[:4]),*stats[4:])
        if self._stats: self._stats.writerow(self.last_stats)
        if self.checkpoint: self.checkpoint.stats.append(list(map(str,self.last_stats)))

    def _adaptive(self, state, params, t, duration, discard, h, stride, count, *,
                  raw=False, initial=False, kind=0, index=0, reference=False):
        self._check()
        require(len(state)==self.dims and count<=MAX_ROWS, "Invalid adaptive input size")
        inputs,npar,axis0,axis1 = self._adaptive_inputs(state,params,t,duration,discard,h,reference)
        blocks = warm = 0
        if kind==3:
            period = self.a["period"]
            require(period>0 and self.a["eps"]>0, "Invalid Lyapunov period or perturbation")
            blocks = self.ratio(duration,period)
            warm = self.ratio(self.a["vtr"],period)
            require(1<=blocks and 0<=warm and blocks+warm<=MAX_STEPS, "Invalid Lyapunov interval")
            inputs += (period,self.a["eps"],self.a["maximum"])
        limit = min(MAX_ROWS,self.max_points) if raw else MAX_ROWS
        args = (npar,1 if raw else kind,count,stride,int(initial),axis0,axis1,
                index,blocks,warm,int(self.job.get("lyap_renorm",0)))
        if self.cuda:
            result = self._kernel(reference).adaptive(inputs,*args,limit)
            if kind==3 and self.carry:
                self.initial = result[0][-1][1][:self.dims]
                result = (result[0][:-1],result[1])
                count -= 1
            return self._cuda_adaptive_output(result,1 if raw else kind,count,limit)
        data = (C.c_char_p*len(inputs))(*(self.fmt(F(x)).encode("ascii") for x in inputs))
        output = []
        error = []
        @_EMIT
        def emit(time, ptr, width):
            try:
                if not ptr:
                    self._check()
                elif time is None:
                    self.last_stats = [C.string_at(ptr+128*i).decode("ascii") for i in range(width)]
                    if self._stats: self._stats.writerow(self.last_stats)
                else:
                    if len(output) >= limit:
                        raise ValueError("Too many adaptive nodes. Increase decimation or the output limit.")
                    if not len(output) % 512: self._check()
                    row = tuple(F(C.string_at(ptr+128*i)) for i in range(min(width,self.dims)))
                    if not all(map(g.is_finite,row)): raise ArithmeticError("Nonfinite state")
                    output.append((F(time),row))
                return 1
            except Exception as exc:
                error.append(exc)
                return 0
        fn = self._kernel(reference).lib.adaptive_run
        fn.argtypes = [C.POINTER(C.c_char_p)]+[C.c_int]*11+[_EMIT]
        fn.restype = C.c_int
        code = fn(data,*args,emit)
        if error: raise error[0]
        if code==-4: raise ValueError("Check adaptive tolerances and step bounds in this precision")
        if code==-2: raise ArithmeticError("Integration diverged or the step cannot advance in this precision")
        require(code==0 and (raw or len(output)==count), "Adaptive solver failed")
        return output

    def rhs(self,state,params,t):
        return self._adaptive(state,params,t,0,0,0,1,1,kind=2)[0][1]

    def rhs_batch(self, samples, params, t0):
        """Evaluate the derivatives needed for Hermite peaks on accepted nodes."""
        batch = self._batch_size(1)
        for first in range(0,len(samples),batch):
            self._check()
            inputs = []
            for t,x in samples[first:first+batch]:
                row,npar,axis0,axis1 = self._adaptive_inputs(x,params,t0+t,0,0,0)
                inputs.append(row)
            results = self._kernel().adaptive_batch(inputs,npar,2,1,1,0,axis0,axis1,0,0,0,0,1)
            require(len(results)==len(inputs),"Incomplete CUDA derivative batch")
            for result in results:
                if result is None:
                    raise ArithmeticError("Nonfinite derivative")
                yield self._cuda_adaptive_output(result,2,1,1)[0][1]

    def lyapunov(self,state,params,h,index):
        out = self._adaptive(state,params,0,self.a["duration"],self.a["discard"],h,1,1+int(self.carry),kind=3,index=index)
        if self.carry and not self.cuda: self.initial = out[1][1]
        return out[0][1]

    def step(self,state,params,h,t=0,reference=False,symmetry=None):
        require(len(state)==self.dims, "Wrong KRS state size")
        if self.job.get("ref_adaptive" if reference else "adaptive")=="1":
            return self._adaptive(state,params,t,h,0,h,1,1,reference=reference)[0][1]
        return self._kernel(reference).step(state,self._values(params,symmetry),h,t,maximum=self.a["maximum"])

    def series(self,state,params,h,steps,stride=1,t=0,reference=False):
        require(len(state)==self.dims and 0<=steps<=MAX_STEPS and stride>0 and not steps%stride,
                "Invalid integration step count")
        if not steps: return []
        require(steps//stride<=MAX_ROWS,"Too many samples")
        if self.job.get("ref_adaptive" if reference else "adaptive")=="1":
            return [x for _,x in self._adaptive(state,params,t,h*steps,0,h,stride,steps//stride,reference=reference)]
        kernel = self._kernel(reference)
        values = self._values(params)
        result = []
        # A bounded DLL call allows cancellation even on long sweeps.
        chunk_size = max(1,min(2048,65536//self.dims))*stride
        if self.cuda and self.bits>=128:
            # CUDA already polls cancellation between launches. Keep a longer
            # series resident and bound the downloaded data to 16 MiB per call.
            chunk_size = max(1,(16<<20)//(self.dims*(self.bits//8)))*stride
        for offset in range(0,steps,chunk_size):
            self._check()
            if self.method=="trajectory":
                base = 0 if self._warming else self.transient
                unit = 70/max(1,self.steps+self.transient)
                self._interval(kernel,unit*(base+offset),unit*(base+min(steps,offset+chunk_size)))
                self._report(unit*(base+offset),"integrating")
            chunk = kernel.series(state,values,h,t,min(steps-offset,chunk_size),stride,
                                  maximum=self.a["maximum"],offset=offset)
            result.extend(chunk)
            state = result[-1]
        return result

    def samples(self,state,params,h,duration,discard,stride=1,include_initial=False):
        require(h>0 and duration>0 and discard>=0 and 1<=stride<=MAX_STEPS,"Invalid sampling interval")
        steps = self.ratio(duration,h)
        n = (steps+stride-1)//stride if include_initial else steps//stride
        if self.adaptive:
            if self.method=="trajectory" and self.cuda:
                self._interval(self._kernel(),0,70)
            return self._adaptive(state,params,self.start_time,duration,discard,h,stride,0 if self.raw_nodes else n,
                                  raw=self.raw_nodes,initial=include_initial)
        skip = self.ratio(discard,h)
        self._warming = True
        if skip: state = self.series(state,params,h,skip,skip,t=self.start_time)[-1]
        self._warming = False
        t0 = self.start_time+h*skip
        rows = [state] if include_initial and n else []
        rows.extend(self.series(state,params,h,(n-len(rows))*stride,stride,t0))
        return [((i+1-int(include_initial))*stride*h,x) for i,x in enumerate(rows)]

    def _fixed_batch(self, indices, h, count, skip):
        kernel = self._kernel()
        seeds = []
        for i in indices:
            x,p,_ = self.seed(i)
            seeds.append((x,self._values(p),h,F(0),self.a["maximum"]))
        batch = self._batch_size(count)
        blocks = (len(seeds)+batch-1)//batch
        unit = self._grid_scale()*len(seeds)/(skip+blocks*count*self.stride)
        base = self._grid_scale()*indices.start
        if skip:
            self._interval(kernel,base,base+skip*unit,"transient")
            warm = kernel.series_batch(seeds,skip,stride=skip)
            require(len(warm)==len(seeds),"Incomplete CUDA transient")
            seeds = [None if end is None else (end[-1],seed[1],h,h*skip,self.a["maximum"])
                     for seed,end in zip(seeds,warm)]
        # A transient returns one state per lane. Only the sampled interval
        # needs the smaller batches sized for the complete output trajectory.
        times = [(i+1)*self.stride*h for i in range(count)]
        for first in range(0,len(seeds),batch):
            self._check()
            block = seeds[first:first+batch]
            active = [seed for seed in block if seed is not None]
            start = base + unit*(skip+first//batch*count*self.stride)
            self._interval(kernel,start,start+unit*count*self.stride)
            results = kernel.series_batch(active,count*self.stride,stride=self.stride) if active else []
            require(len(results)==len(active),"Incomplete CUDA batch")
            valid = iter(results)
            for seed in block:
                # Even a failed transient occupies its original grid position.
                states = None if seed is None else next(valid)
                if states is not None:
                    require(len(states)==count,"CUDA solver missed output samples")
                yield None if states is None else list(zip(times,states))

    def _grid_scale(self):
        return (90 if self.method=="basins" else 95 if self.method=="dft" else 99)/self.count

    def basin_batches(self,duration,discard,layout=(7,0)):
        """Return one compact signal summary per trajectory, in grid order."""
        h=self.a["h"]
        steps=self.ratio(duration,h)
        skip=self.ratio(discard,h)
        count=(steps+int(self.adaptive)*(self.stride-1))//self.stride
        if self.raw_nodes:
            count=0
        else:
            require(2*int(self.fixed_probe or self.method=="basins")<count<=MAX_ROWS,"Invalid sweep sample count")
            require(self.adaptive or max(count*self.stride,skip)<=MAX_STEPS,"Invalid integration step count")
        kernel=self._kernel(basins=True)
        # Bound both host-side seed packing and large BDF workspaces independently
        # of the integration length. A long discard needs no separate output.
        batch=max(1,min(4096 if self.checkpoint else 32768,1048576//(self.dims+self.extra+self.nparams+16),
                        (64*1024*1024)//max(kernel.module.workspace,kernel.size*(layout[0]+32*layout[1]))))
        raw_limit=min(MAX_ROWS,self.max_points) if self.raw_nodes else 0
        t0=self.start_time if self.raw_nodes else F(0)
        t_after=h*skip
        def seed_row(index):
            state,params,_=self.seed(index)
            if self.adaptive:
                return self._adaptive_inputs(state,params,t0,duration,discard,h)
            values=self._values(params)
            return (*state,*values,h,t_after,self.a["maximum"]),len(values),0,0

        def pack(row):
            return b"".join(runner.encoded(F(v),self.bits) for v in row)

        # A Cartesian IC grid only has 2*n distinct coordinates. Round and
        # encode each once, keeping the original MPFR spacing and signed zero.
        template,npar,axis0,axis1=seed_row(self.recovered)
        if len(self.axes)==2 and all(axis.startswith("x") for axis in self.axes):
            offsets=[int(axis[1:]) * kernel.size for axis in self.axes]
            grid=[tuple(runner.encoded(v,self.bits) for v in self.coords(i*(self.n+1)))
                  for i in range(self.n)]
            seed=bytearray(pack(template))
            def packed(index):
                j,i=divmod(index,self.n)
                seed[offsets[0]:offsets[0]+kernel.size]=grid[i][0]
                seed[offsets[1]:offsets[1]+kernel.size]=grid[j][1]
                return bytes(seed)
        else:
            def packed(index):
                return pack(seed_row(index)[0])

        for first in range(self.recovered,self.count,batch):
            stop=min(first+batch,self.count)
            rows=[]
            for i in range(first,stop):
                if i%512==0: self._check()
                rows.append(packed(i))
            self._interval(kernel,self._grid_scale()*first,self._grid_scale()*stop)
            results=kernel.basin_batch(rows,npar,count,self.stride,skip,raw_limit=raw_limit,
                                         axis0=axis0,axis1=axis1,layout=layout)
            for result in results:
                if result is None:
                    yield None
                else:
                    raw,stats=result
                    if stats is not None: self._record_stats(stats)
                    yield raw

    def _batch_size(self, count):
        # Bound host MPFR objects, including time stamps, scratch coordinates
        # and per-lane parameters. Large trajectories run one at a time.
        width = self.nparams+16+(self.dims+self.extra+2)*(count+1)
        # A dense fixed-step grid with 500 samples used to launch only 86
        # trajectories at once. Allow a larger batch within the 64 MiB GPU cap.
        words = 1048576 if self.cuda and self.grid and not self.adaptive else 262144
        lanes = min(4096,words//width)
        if self.adaptive:
            # BDF workspaces can grow quadratically with state dimension.
            module = getattr(self._kernel(),"module",None)
            if module is not None:
                lanes = min(lanes,(64*1024*1024)//max(1,module.workspace))
        return max(1,lanes)

    def cuda_time(self, state, params, h, steps, replicas):
        """One Performance repeat, including all replica and time chunks."""
        kernel = self._kernel()
        start = len(self.ms)
        if self.adaptive:
            row,npar,axis0,axis1 = self._adaptive_inputs(state,params,0,h*steps,0,h)
        else:
            row = (state,self._values(params),h,F(0),self.a["maximum"])
        batch = self._batch_size(1)
        for i in range(0,replicas,batch):
            self._check()
            seeds = [row]*min(batch,replicas-i)
            if self.adaptive:
                results = kernel.adaptive_batch(seeds,npar,0,1,steps,0,axis0,axis1,i,0,0,0,1)
            else:
                results = kernel.series_batch(seeds,steps,stride=steps)
            require(len(results)==len(seeds),"Incomplete CUDA replica batch")
            if any(r is None for r in results):
                raise ArithmeticError("Divergent replica")
        require(len(self.ms)>start,"Missing CUDA kernel time")
        return 1000*sum(map(F,self.ms[start:]),F(0))

    def sample_batches(self, duration, discard):
        """Uniform CUDA sweeps. Consume each grid seed before its overrides change."""
        h = self.a["h"]
        steps = self.ratio(duration,h)
        count = (steps+self.stride-1)//self.stride if self.adaptive else steps//self.stride
        require(0<count<=MAX_ROWS,"Invalid sweep sample count")
        skip = self.ratio(discard,h)
        require(self.adaptive or max(count*self.stride,skip)<=MAX_STEPS,"Invalid integration step count")
        batch = self._batch_size(1 if skip and not self.adaptive else count)
        for first in range(self.recovered,self.count,batch):
            self._check()
            indices = range(first,min(first+batch,self.count))
            if not self.adaptive:
                yield from self._fixed_batch(indices,h,count,skip)
                continue
            inputs = []
            for i in indices:
                x,p,_ = self.seed(i)
                row,npar,axis0,axis1 = self._adaptive_inputs(x,p,0,duration,discard,h)
                inputs.append(row)
            self._interval(self._kernel(),first*self._grid_scale(),indices.stop*self._grid_scale())
            results = self._kernel().adaptive_batch(inputs,npar,0,count,self.stride,1,
                                                    axis0,axis1,first,0,0,0,MAX_ROWS)
            require(len(results)==len(indices),"Incomplete adaptive CUDA batch")
            for result in results:
                if result is None:
                    yield None
                    continue
                try:
                    rows = self._cuda_adaptive_output(result,0,count,MAX_ROWS)
                except ArithmeticError:
                    rows = None
                yield rows

    def rows(self,progress):
        from vector_analysis import rows
        self.progress = progress
        self._check()
        if self.adaptive:
            with (self.folder/"adaptive.csv").open("x",newline="",encoding="ascii") as f:
                self._stats = csv.writer(f,lineterminator="\n")
                self._stats.writerow(["accepted","rejected","forced","rhs","hmin","hmax","hmean"])
                yield from rows(self,progress)
        else:
            yield from rows(self,progress)
