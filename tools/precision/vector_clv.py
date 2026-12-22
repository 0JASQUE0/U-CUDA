"""Windowed covariant Lyapunov vectors. Plane order follows LSPlane."""
from collections import deque
import gmpy2 as g

F = g.mpfr
PLANES = ("class","p","pseudo","hyp_q","hyp_q1","expansion","speed",
          "below","nonexp1","nonexp4","nonexp16","min_rate")


def dot(x,y):
    return sum((u*v for u,v in zip(x,y)),F(0))


def unit(v):
    scale = max(map(abs,v))
    if not scale or not g.is_finite(scale):
        raise ArithmeticError("Singular CLV frame")
    v = [x/scale for x in v]
    norm = g.sqrt(dot(v,v))
    return [x/norm for x in v]


def seed(n):
    state = 12345
    cols = []
    for j in range(n):
        v = []
        for i in range(n):
            state = (state*1664525+1013904223)&0xffffffff
            v.append(F(0) if i>j else F(1) if i==j else F(state>>8)/16777216-F(".5"))
        cols.append(unit(v))
    return cols


def backward(r,cols):
    for j,v in enumerate(cols):
        for i in range(j,-1,-1):
            v[i] = (v[i]-sum((r[k][i]*v[k] for k in range(i+1,j+1)),F(0)))/r[i][i]
        cols[j] = unit(v)


def largest_eigenvalue(a):
    n = len(a)
    tol = g.mul_2exp(F(1),2-g.get_context().precision)
    for _ in range(32):
        done = True
        for i in range(n):
            for j in range(i+1,n):
                z = a[i][j]
                if abs(z)<=tol: continue
                done = False
                t = (a[j][j]-a[i][i])/(2*z)
                t = (-1 if t<0 else 1)/(abs(t)+g.hypot(F(1),t))
                u = 1/g.hypot(F(1),t)
                a[i][i] -= t*z
                a[j][j] += t*z
                a[i][j] = a[j][i] = F(0)
                for k in range(n):
                    if k==i or k==j: continue
                    x,y = a[k][i],a[k][j]
                    a[k][i] = a[i][k] = u*(x-t*y)
                    a[k][j] = a[j][k] = u*(y+t*x)
        if done: return max(row[k] for k,row in enumerate(a))
    raise ArithmeticError("CLV angle did not converge")


def angles(cols):
    tail = []
    for p in range(len(cols)-1,0,-1):
        v = cols[p][:]
        for _ in range(2):
            for q in tail:
                projection = dot(v,q)
                v = [x-projection*y for x,y in zip(v,q)]
        if max(map(abs,v))<=F("1e-12"): raise ArithmeticError("Degenerate CLV basis")
        tail.append(unit(v))
        rows = [q[:p] for q in tail]
        if len(rows)>p: rows = list(zip(*rows))
        value = largest_eigenvalue([[dot(x,y) for y in rows] for x in rows])
        yield p,g.acos(g.sqrt(max(F(0),min(F(1),value))))


class Classification:
    def __init__(self,pb,blocks,period):
        self.pb,self.blocks,self.period = pb,blocks,period
        j = pb.job
        self.n = n = pb.dims
        self.p = int(j["lc_p"])
        self.burn = int(j["lc_back"])
        self.window = int(j["lc_window"])
        self.angle,self.gap,self.zero,self.hyp,self.speed = (F(j["lc_"+k]) for k in ("angle","gap","zero","hyp","speed"))
        self.is_map = j["lc_map"]=="1"
        self.flow = not self.is_map and j["lc_timed"]!="1"
        if (n<2 or not 0<=self.p<n or self.burn<0 or 2*self.burn>=blocks or self.window<1
                or self.gap<0 or self.speed<0 or min(self.angle,self.hyp)<0
                or max(self.angle,self.hyp)>g.const_pi()/2+F("1e-15") or (self.zero<0 and self.zero!=-1)):
            raise ValueError("Check CLV thresholds, dimension, window and backward transient")
        self.ring = deque(maxlen=self.window+self.burn)
        self.rates = [deque(maxlen=16) for _ in range(n)]
        self.counts = [[0]*3 for _ in range(n)]
        self.minimum = [F("inf")]*n
        self.theta = [F("inf")]*n
        self.below = [0]*n
        self.min_speed,self.total_speed = F("inf"),F(0)
        self.step = 0
        self.failed = False

    def push(self,state,params,t,h,basis,differences,lengths,eps,future=None):
        self.step += 1
        if not self.is_map and self.step<=self.blocks-self.burn:
            if future is None:
                future = self.pb.step(state,params,h,t)
            delta = [y-x for x,y in zip(state,future)]
            speed = g.sqrt(dot(delta,delta))/h
            self.total_speed += speed
            self.min_speed = min(self.min_speed,speed)
        if self.failed: return
        r = []
        volume = F(0)
        for j,diff in enumerate(differences):
            diag = lengths[j]/eps
            r.append([dot(basis[i],diff)/eps for i in range(j)]+[diag])
            p = j+1
            if p==self.n: break
            volume += g.log(diag)/self.period
            self.minimum[p] = min(self.minimum[p],volume)
            self.rates[p].append(volume)
            for i,width in enumerate((1,4,16)):
                if self.step>=width and sum(list(self.rates[p])[-width:],F(0))<=0:
                    self.counts[p][i] += 1
        self.ring.append(r)
        samples = self.step-self.burn
        if samples<=0 or (samples%self.window and self.step!=self.blocks): return
        size = (samples-1)%self.window+1+self.burn
        cols = seed(self.n)
        try:
            for k,frame in enumerate(reversed(self.ring)):
                if not k%32: self.pb._check()
                if self.burn<=k<self.step-self.burn:
                    for p,theta in angles(cols):
                        self.theta[p] = min(self.theta[p],theta)
                        self.below[p] += int(theta<self.angle)
                if k+1==size: break
                backward(frame,cols)
        except ArithmeticError:
            self.failed = True

    def finish(self,le):
        zero = self.zero if self.zero>=0 else max(F(".0001"),F(".001")*abs(le[0]))
        flow = min(range(self.n),key=lambda i:abs(le[i])) if self.flow else -1
        p,q,neutral,volume = self.p,0,False,F(0)
        sums = [volume]
        for i,v in enumerate(le):
            if i!=flow:
                q += int(v>zero)
                neutral |= abs(v)<=zero
                volume += v
            sums.append(volume)
            if not self.p and volume>zero and i+1<self.n: p=i+1
        unordered = any(b>a+zero for a,b in zip(le,le[1:]))
        if self.flow and q and abs(le[flow])>max(10*zero,F(".1")*max(le)): unordered = True
        nan = F("nan")
        speed = self.min_speed/(self.total_speed/(self.blocks-self.burn)) if self.total_speed else nan
        result = [0,p,nan,nan,nan,nan,speed,nan,nan,nan,nan,nan]
        if self.failed:
            result[0] = -1 if q else 0
            return result
        if 0<q<self.n: result[3] = self.theta[q]
        if self.flow and 0<q<self.n-1: result[4] = self.theta[q+1]
        if q: result[0] = 4
        if p:
            result[2] = self.theta[p]
            result[7] = F(self.below[p])/(self.blocks-2*self.burn)
            for i,width in enumerate((1,4,16)):
                if self.blocks>=width: result[8+i] = F(self.counts[p][i])/(self.blocks+1-width)
            result[5],result[11] = 1-result[8],self.minimum[p]
            threshold = max(self.angle,self.hyp) if self.flow else self.angle
            hyper = not neutral and result[3]>=threshold and (not self.flow or
                    (result[4]>=threshold and (not self.speed or speed>=self.speed)))
            if q and not unordered and le[p-1]-le[p]>=self.gap and sums[p]>zero:
                result[0] = 1 if self.theta[p]<self.angle else 3 if hyper else 2
        return result
