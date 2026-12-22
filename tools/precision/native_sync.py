"""FastSync PID_TRS in the worker's IEEE MPFR context."""
from collections import deque
from itertools import islice
from operator import add, sub, mul, truediv
import gmpy2 as g

F = g.mpfr


def _integrator(pb):
    """Evaluate the same restricted postfix equations as the trajectory worker."""
    if pb.model != "custom" or not 1 <= pb.dims <= 3 or pb.scheme not in (0, 1, 2, 5, 6, 7):
        raise ValueError("FastSync needs 1-3 custom equations and a fixed explicit ODE scheme")
    if 5 in pb.ops:
        raise ValueError("FastSync requires autonomous equations (no explicit t)")
    programs = [pb.ops[i*96:(i+1)*96] for i in range(pb.dims)]
    binary = (add, sub, mul, truediv)

    def evaluate(program, x):
        stack = []
        for op in program:
            if not op:
                break
            if 1 <= op <= 3:
                stack.append(x[op-1])
            elif op >= 10:
                stack.append(pb.constants[op-10])
            elif op in (4, -1):
                stack.append(pb.a["p" if op == 4 else "q"])
            elif op in (-2, -3):
                stack[-1] = g.sqrt(stack[-1]) if op == -2 else abs(stack[-1])
            elif 6 <= op <= 9:
                right = stack.pop()
                stack[-1] = binary[op-6](stack[-1], right)
            else:
                raise ValueError("Unsupported FastSync expression")
        return stack[0]

    def rhs(x):
        return tuple(evaluate(program, x) for program in programs)

    step = make_step(pb)
    return lambda x, h: step(rhs, x, h)


def make_step(pb):
    """Autonomous node step shared by FastSync and Network."""
    sixth = F(1)/6
    table = []
    if pb.scheme in (6, 7):
        # runner.RK_TABLE follows the four native constants. Each row has
        # one stage time followed by all coefficients for that stage.
        index = 4 if pb.scheme == 6 else 4 + sum(range(2, 8))
        for count in range(1, pb.scheme+1):
            table.append(pb.constants[index+1:index+1+count])
            index += 1 + count

    def step(rhs, x, h):
        if pb.scheme == 5:
            updated = list(x)
            for i in range(len(x)):
                updated[i] += h*rhs(updated)[i]
            return tuple(updated)
        if table:
            slopes = []
            stage = x
            for weights in table:
                slopes.append(rhs(stage))
                stage = tuple(v + h*sum((w*d for w, d in zip(weights, ds)), F(0))
                              for v, ds in zip(x, zip(*slopes)))
            return stage

        def shift(slope, delta):
            return tuple(v + delta*d for v, d in zip(x, slope))
        a = rhs(x)
        if pb.scheme == 3:
            return a
        if pb.scheme == 1:
            return shift(a, h)
        b = rhs(shift(a, h/2))
        if pb.scheme == 2:
            return shift(b, h)
        c = rhs(shift(b, h/2))
        d = rhs(shift(c, h))
        # Preserve the order of the native scheme_rk4 expression.
        return tuple(v + h*(u + 2*w + 2*y + z)*sixth for v, u, w, y, z in zip(x, a, b, c, d))
    return step


def _offset(seed,cell,component):
    mask = (1<<64)-1
    x = seed ^ (cell*0x9E3779B97F4A7C15) ^ (component*0xD1B54A32D192ED03)
    x = (x+0x9E3779B97F4A7C15)&mask
    x = ((x^(x>>30))*0xBF58476D1CE4E5B9)&mask
    x = ((x^(x>>27))*0x94D049BB133111EB)&mask
    return g.mul_2exp(F((x^(x>>31))>>11),-52)-1


def _mix(history,before,after,beta,tau):
    def dot(x,y):
        return sum((u*v for u,v in zip(x,y)),F(0))
    def diff(x,y):
        return tuple(u-v for u,v in zip(x,y))
    residual = diff(after,before)
    norm = g.sqrt(dot(residual,residual))
    if history and norm>history[-1][2]: history.clear()
    history.append((before,residual,norm))
    n = len(history)-1
    if not n or norm>=tau: return after
    dx,df = ([diff(history[i+1][k],history[i][k]) for i in range(n)] for k in (0,1))
    a = [[dot(x,y) for y in df]+[dot(x,residual)] for x in df]
    lam = F("1e-10")*sum((a[i][i] for i in range(n)),F(0))+F("1e-300")
    for i in range(n): a[i][i] += lam
    for i in range(n):
        pivot = max(range(i,n),key=lambda j:abs(a[j][i]))
        a[pivot],a[i] = a[i],a[pivot]
        if not a[i][i]: return after
        for j in range(i+1,n):
            ratio = a[j][i]/a[i][i]
            for k in range(i,n+1): a[j][k] -= ratio*a[i][k]
    gamma = [F(0)]*n
    for i in reversed(range(n)):
        gamma[i] = (a[i][n]-dot(a[i][i+1:n],gamma[i+1:]))/a[i][i]
    value = tuple(x-dot(u,gamma)+beta*(r-dot(v,gamma))
                  for x,r,u,v in zip(before,residual,zip(*dx),zip(*df)))
    return value if all(map(g.is_finite,value)) else after


def _wide_sync(pb):
    return pb.cuda and pb.bits>=128 and not pb.adaptive and not pb.extra


def rows(pb, progress, vectors=None):
    a, job = pb.a, pb.job
    expected = g.ieee(pb.bits).precision
    if (pb.io != pb.bits or g.get_context().precision != expected or
            any(x.precision != expected for x in (*a.values(), *getattr(pb, "constants", ())))):
        raise ValueError("FastSync requires full IEEE precision for input, arithmetic and output")
    h, threshold = a["h"], a["fs_error_trs"]
    cycles = int(job.get("iter_of_synchr", "100"))
    stride = int(job.get("pre_scaller", "1"))
    estimator = int(job.get("error_estim", "2"))
    err_var = int(job.get("err_var", "-1"))
    bidir = int(job.get("type_of_synch", "0"))
    method = int(job.get("sync_method",0)) if vectors is not None else 0
    obs = int(job.get("gn_obs",0))
    trace = int(job.get("trace_point",-1))
    grid = vectors is not None and pb.grid
    if method not in range(4) or not 0<=obs<pb.dims or (grid and method in (1,3)):
        raise ValueError("Invalid FastSync observer or grid mode")
    if trace>=0 and (grid or method==1 or 2*cycles*pb.window>16777216):
        raise ValueError("Invalid or oversized FastSync trace")
    if trace>=0: estimator = 2
    pid = vectors is not None and job.get("pid")=="1"
    random = vectors is not None and job.get("ic_random")=="1"
    depth = int(job.get("aa_m",0)) if vectors is not None else 0
    if depth and (not 1<=depth<=5 or bidir or estimator==7):
        raise ValueError("Anderson requires 1-5 history entries and unidirectional coupling without Benettin")
    if bidir not in (0, 1) or not 0 <= estimator <= (7 if vectors is not None and not bidir else 6) or not -1 <= err_var < pb.dims:
        raise ValueError("FastSync requires coupling 0 or 1, estimator 0-6 and a valid error variable")
    if cycles < 1 or stride < 1 or threshold <= 0 or h <= 0:
        raise ValueError("FastSync requires positive iterations, decimation, error threshold and step")
    length = pb.window
    count = pb.count if grid else pb.steps // stride
    if not 2 <= length <= 1048576 or not 1 <= count <= 1048576:
        raise ValueError("FastSync needs 2-1048576 points per window and 1-1048576 output points")
    # Bound actual CPU work, including all forward/backward passes and the master.
    work = pb.transient + length-1 + (count-1)*stride + 2*(length-1)*cycles*count*(1+bidir)
    slave_skip = pb.ratio(pb.scalar(job.get("slave_discard","0")),h) if grid else 0
    if slave_skip<0: raise ValueError("Negative slave transient")
    if grid:
        work = count*(pb.transient+slave_skip+length-1+2*(length-1)*cycles*(1+bidir))
    if trace>=0:
        count = 1
        work = (length-1)*(1+2*cycles*(1+bidir))
    if method==3:
        columns = 0 if job.get("rc_analytic")=="1" else pb.dims
        work += 2*(length-1)*cycles*count*(columns+int(estimator==7))
    if method==1:
        bank_size = pb.ratio(abs(pb.scalar(job["gn_bank_time"])),h)
        work = 2*pb.transient+bank_size+length+(count-1)*stride
    if vectors is None and work > 16777216:
        raise ValueError("FastSync exceeds 16777216 CPU steps. Reduce duration, window or iterations, or increase decimation.")
    if vectors is None:
        step = _integrator(pb)
        axes = "xyz"[:pb.dims]
        master = tuple(a[c+"0"] for c in axes)
        initial = tuple(a["slave_"+c] for c in axes)
        forward = tuple(a["kf_"+c] for c in axes)
        backward = tuple(a["kb_"+c] for c in axes)
    else:
        def gains(prefix):
            return tuple(pb.scalar(job.get(prefix+str(i), "0")) for i in range(pb.dims))
        master = pb.initial
        initial, forward, backward = map(gains, ("slave_", "kf_", "kb_"))
        if pid:
            ki = gains("kif_"),gains("kib_")
            kd = gains("kdf_"),gains("kdb_")
            if any(abs(x)>=1 for row in kd for x in row): raise ValueError("FastSync needs |Kd| < 1")
        if depth:
            beta,tau = pb.scalar(job["aa_beta"]),pb.scalar(job["aa_tau"])
            if not 0<beta<=1 or tau<=0: raise ValueError("Check Anderson mixing and threshold")
        if random or estimator==7:
            eps = abs(pb.scalar(job.get("ic_eps","1e-3")))
            seed = int(job.get("ic_seed","12345"))
            if not eps or seed<0: raise ValueError("Check FastSync offset and seed")
        if estimator==7: warm = min(cycles-1,max(0,int(job.get("gs_warmup",0))))
    measured = range(pb.dims) if err_var == -1 else (err_var,)
    done = 0

    if (vectors is not None and _wide_sync(pb)
            and method in (0,2) and trace<0 and not depth and estimator<7
            and (grid or stride<2**31)
            and pb.transient+slave_skip+length+2*cycles*(length-1)<2**31
            and (length+6)*pb.dims*(pb.bits//8)<=64<<20):
        from cuda_sync import rows as cuda_rows
        offset = (lambda i,j: eps*_offset(seed,i,j)) if random else None
        yield from cuda_rows(pb,progress,vectors,count,cycles,0 if grid else stride,
                             slave_skip,initial,forward,backward,(ki,kd) if pid else None,
                             bidir,obs if method==2 else -1,estimator,err_var,offset)
        return

    def advance(x, delta, index, ref=None, gains=None, memory=None):
        nonlocal done
        if done % (32 if vectors is not None else 512) == 0 and not progress(
                min(25,done*25/work) if method==1 else done*100/work):
            raise RuntimeError("Cancelled")
        done += 1
        out = step(x, delta) if vectors is None else pb.step(x, pb.params, delta, t=h*index)
        if ref is not None:
            # Use pre-step states and positive h for both directions (fastsync.cuh).
            error = tuple(r-s for r,s in zip(ref,x))
            correction = [k*(error[obs] if method==2 else e) for k,e in zip(gains,error)]
            if pid:
                b = int(delta<0)
                for j,e in enumerate(error):
                    integral,prev = memory.get(j,(F(0),e))
                    integral += h*e
                    correction[j] += ki[b][j]*integral
                    correction[j] += kd[b][j]*((e-prev)/h)
                    memory[j] = integral,e
            out = tuple(v+h*ctrl for v,ctrl in zip(out,correction))
        if not all(g.is_finite(v) and (not a["maximum"] or abs(v)<=a["maximum"]) for v in out):
            raise ArithmeticError("Nonfinite FastSync trajectory")
        return out

    def error2(m, s):
        return sum(((m[j]-s[j])**2 for j in measured), F(0))

    if method in (1,3):
        from sync_observers import GaussNewton, Riccati
    if method==1: gn = GaussNewton(pb,obs,advance,progress)

    def estimate(window, start_step, slave):
        if method==1: return gn.estimate(list(window),start_step,estimator,threshold,error2)
        rc = Riccati(pb,obs) if method==3 else None
        if rc: window = list(window)
        def record(cycle,back,i,master,other):
            if trace>=0:
                pb.trace.writerow((cycle,back,i,g.sqrt(error2(master,other)),
                                   rc.mahalanobis(master,other) if rc else 0))
        m, s = window[0], slave
        if estimator==7:
            # The first Gram-Schmidt column is independent of all later columns.
            s = (m[0]+eps,*m[1:])
            total = F(0)
            for cycle in range(cycles):
                for sign,refs,k in ((1,window,forward),(-1,reversed(window),backward)):
                    memory = {}
                    for i,ref in enumerate(islice(refs,length-1)):
                        j = i if sign==1 else length-1-i
                        if rc:
                            if not i and (cycle or sign<0): rc.turn()
                            s = rc.step(advance,s,sign*h,start_step+j,window[j+sign],ref)
                        else:
                            s = advance(s,sign*h,start_step+j,ref,k,memory)
                diff = [u-v for u,v in zip(s,m)]
                norm = g.sqrt(sum((x*x for x in diff),F(0)))
                if not norm: raise ArithmeticError("Degenerate Benettin perturbation")
                if cycle>=warm: total += g.log10(norm/eps)
                s = tuple(x+d/norm*eps for x,d in zip(m,diff))
            return total/(cycles-warm)
        history = deque(maxlen=depth+1)
        start = g.sqrt(error2(m, s)) if estimator >= 4 else None
        squared = F(0)
        for cycle in range(cycles):
            before = s
            if rc and cycle: rc.turn()
            ps,pm = {},{}
            for i, ref in enumerate(islice(window, length-1)):
                if not bidir:
                    m = ref
                # The native estimator samples BEFORE the last forward step.
                if estimator == 0 and cycle == cycles-1:
                    squared += error2(m, s)
                elif estimator in (1, 2) and i == length-2:
                    squared = error2(m, s)
                elif estimator == 3 and g.sqrt(error2(m, s)) <= threshold:
                    return (i+1)*h
                previous = s
                record(cycle,0,i,m,s)
                s = (rc.step(advance,s,h,start_step+i,window[i+1]) if rc else
                     advance(s, h, start_step+i, m, forward, ps))
                if bidir:
                    m = advance(m, h, start_step+i, previous, forward, pm)
            record(cycle,0,length-1,m if bidir else window[-1],s)
            if rc: rc.turn()
            if estimator == 1 and g.sqrt(squared) <= threshold:
                return F(cycle+1)
            ps,pm = {},{}
            for i, ref in enumerate(islice(reversed(window), length-1)):
                previous = s
                index = start_step + length-1-i
                record(cycle,1,length-1-i,m if bidir else ref,s)
                s = (rc.step(advance,s,-h,index,window[length-2-i]) if rc else
                     advance(s, -h, index, m if bidir else ref, backward, ps))
                if bidir:
                    m = advance(m, -h, index, previous, backward, pm)
            record(cycle,1,0,m if bidir else window[0],s)
            if depth and cycle+1<cycles: s = _mix(history,before,s,beta,tau)
        if estimator == 1:
            return F(cycles)
        if estimator == 3:
            return length*h
        if estimator >= 4:
            ratio = g.sqrt(error2(m if bidir else window[0], s))/start
            if not g.is_finite(ratio) or (estimator != 4 and ratio == 0):
                raise ArithmeticError("Undefined FastSync contraction. Check initial states and error variable.")
            if estimator == 4:
                return ratio
            return g.log10(ratio) if estimator == 5 else g.log10(ratio)/cycles
        rms = g.sqrt(squared/(length-1) if estimator == 0 else squared)
        return min(F(3), g.log10(max(threshold, rms)))

    def shifted(point,i):
        return tuple(x+eps*_offset(seed,i,j) for j,x in enumerate(point))

    if grid:
        swap = job.get("swap")=="1"
        for cell in range(count):
            if not progress(100*cell/count): raise RuntimeError("Cancelled")
            u,v = pb.coords(cell)
            try:
                x,y = master,initial
                state = list(y if swap else x)
                for axis,value in zip(pb.axes,(u,v)): state[int(axis[1:])] = value
                if swap: y = tuple(state)
                else: x = tuple(state)
                for k in range(pb.transient): x = advance(x,h,k)
                for k in range(slave_skip): y = advance(y,h,k)
                if random:
                    if swap: x = shifted(y,cell)
                    else: y = shifted(x,cell)
                window = [x]
                for k in range(length-1): window.append(advance(window[-1],h,k+pb.transient))
                value = estimate(window,pb.transient,y)
            except ArithmeticError:
                value = F("nan")
            yield cell%pb.n,cell//pb.n,u,v,value,F(0),int(g.is_finite(value)),F(0)
        return
    for k in range(pb.transient):
        master = advance(master, h, k)
    window = deque([master], maxlen=length)
    index = pb.transient
    for i in range(count):
        for _ in range(length-1 if i == 0 else stride):
            master = advance(master, h, index)
            index += 1
            window.append(master)
        x, y, z = (window[0] + (F(0), F(0)))[:3]
        start = pb.transient+i*stride
        if method==1 and not progress(25+75*i/count): raise RuntimeError("Cancelled")
        value = estimate(window,start,shifted(window[0],trace if trace>=0 else i) if random else initial)
        if vectors is not None:
            vectors.writerow((i, 0, start*h, value, *window[0]))
        yield i, 0, x, y, value, z, 0, start*h
