"""Continuous Neural schedules with CUDA node updates and CUDA or MPFR coupling."""
import csv
import gmpy2 as g
import native_network
import cuda_network

F = g.mpfr


def _order(points,events,t0,dt,end):
    real,imag = [F(0)]*points,[F(0)]*points
    count,quiet = [0]*points,[0]*points
    for series in events:
        widest = F(0)
        for start,stop in zip(series,series[1:]):
            widest = max(widest,stop-start)
            for i in range(max(0,int(g.ceil((start-t0)/dt))),points):
                t = t0+i*dt
                if t>=stop: break
                s,c = g.sin_cos(2*g.const_pi()*(t-start)/(stop-start))
                real[i] += c
                imag[i] += s
                count[i] += 1
        if not series or (len(series)>1 and end-series[-1]>2*widest):
            first = max(0,int(g.ceil((series[-1]-t0)/dt))) if series else 0
            if first<points: quiet[first] += 1
    silent = 0
    for i in range(points):
        silent += quiet[i]
        den = silent+count[i]
        yield g.hypot(real[i],imag[i])/den if count[i] and den==len(events) else F("nan")


def rows(pb,progress,vectors):
    job = pb.job
    schedule = int(job["neural_schedule"])
    starts = list(map(int,job["pop_start"].split(",")))
    order = int(job.get("order_var",-1))
    threshold = pb.scalar(job.get("order_threshold") or "0")
    h,stride,d = pb.a["h"],pb.stride,pb.dims
    points = 1+pb.steps//stride
    if (schedule not in range(4) or pb.adaptive or not pb.cuda or not -1<=order<d
            or starts[0]!=0 or starts[-1]!=pb.n or any(i>=j for i,j in zip(starts,starts[1:]))
            or pb.steps<1 or points*pb.n>8388608):
        raise ValueError("Check Neural populations, schedule and recording stride")
    if points*(pb.n+2*(len(starts)-1))*d*8>int(job.get("output_bytes",1<<30)):
        raise ValueError("Increase Neural output limit or sampling stride")
    initial = native_network._nodes(pb,pb.scalar)
    incoming = native_network._incoming(pb,d+pb.nparams,pb.scalar)
    total = pb.transient+pb.steps
    states = cuda_network.samples(pb,progress,initial,incoming,stride)
    if states is None:
        states = _host_samples(pb,initial,incoming,schedule,total)

    events = [[] for _ in initial]
    last = None
    t0,dt = pb.transient*h,stride*h
    groups = list(zip(starts,starts[1:]))
    with (pb.folder/"populations.csv").open("x",newline="",encoding="ascii") as out:
        writer = csv.writer(out,lineterminator="\n")
        writer.writerow(["index","population",*(f"mean{k}" for k in range(d)),*(f"sd{k}" for k in range(d))])
        for step,values in states:
            index = (step-pb.transient)//stride
            for i,x in enumerate(values):
                if order>=0 and last is not None and last[i][order]<threshold<=x[order]:
                    a = last[i][order]
                    events[i].append(step*h-dt+dt*(threshold-a)/(x[order]-a))
                vectors.writerow((index,i,step*h,F(0),*x))
                a,b,c = (x+(F(0),F(0)))[:3]
                yield index,i,step*h,F(0),a,b,0,c
            last = values
            for pop,(lo,hi) in enumerate(groups):
                means = [sum(col,F(0))/(hi-lo) for col in zip(*values[lo:hi])]
                sd = [g.sqrt(sum(((v-m)**2 for v in col),F(0))/(hi-lo))
                      for col,m in zip(zip(*values[lo:hi]),means)]
                writer.writerow((index,pop,*means,*sd))
    if order>=0:
        pb._report(96,"synchrony")
        with (pb.folder/"synchrony.csv").open("x",newline="",encoding="ascii") as out:
            writer = csv.writer(out,lineterminator="\n")
            writer.writerow(("population","index","R"))
            for k,(lo,hi) in enumerate(groups):
                pb._check()
                for i,value in enumerate(_order(points,events[lo:hi],t0,dt,total*h)):
                    writer.writerow((k,i,value))


def _host_samples(pb,initial,incoming,schedule,total):
    h,d = pb.a["h"],pb.dims
    params = [x[d:] for x in initial]
    values = [pb._values(p) for p in params]
    states = [x[:d] for x in initial]
    maximum = pb.a["maximum"]
    kernel = pb._kernel()
    batch = pb._batch_size(1)

    def coupling(x):
        data = [u+p for u,p in zip(x,params)]
        z = [[F(0)]*d for _ in x]
        for i,edges in enumerate(incoming):
            if not i%512: pb._check()
            for src,w,law in edges:
                for k,fn in law: z[i][k] += fn(data[i],data[src],w)
        return z

    def local(x,t):
        out = []
        for first in range(0,len(x),batch):
            block = [(x[i],values[i],h,t,0) for i in range(first,min(len(x),first+batch))]
            for row in kernel.series_batch(block,1):
                if row is None: raise ArithmeticError("Divergent Neural node")
                out.append(row[0])
        return out

    def add(x,y,scale):
        return [tuple(u+scale*v for u,v in zip(a,b)) for a,b in zip(x,y)]

    def evolve(x,t):
        if schedule==3:
            def rhs(state,time):
                return add(local(state,time),coupling(state),F(1))
            a = rhs(x,t)
            b = rhs(add(x,a,h/2),t+h/2)
            c = rhs(add(x,b,h/2),t+h/2)
            z = rhs(add(x,c,h),t+h)
            return add(x,add(add(add(a,b,F(2)),c,F(2)),z,F(1)),h/6)
        c = coupling(x)
        if schedule==0: return add(local(x,t),c,h)
        pred = add(x,c,h)
        if schedule==1: return local(pred,t)
        mean = [tuple((a+b)/2 for a,b in zip(u,v)) for u,v in zip(x,pred)]
        return local(add(mean,coupling(pred),h/2),t)

    for step in range(total+1):
        pb._report(95*step/total,"integrating")
        if step:
            states = evolve(states,(step-1)*h)
            for x in states:
                if any(not g.is_finite(u) or (maximum and abs(u)>maximum) for u in x):
                    raise ArithmeticError("Neural node exceeded the divergence bound")
        if step>=pb.transient and (step-pb.transient)%pb.stride==0:
            yield step,states
