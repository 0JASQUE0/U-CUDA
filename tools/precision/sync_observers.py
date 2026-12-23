"""FastSync observer updates in the selected IEEE context. Integration uses the supplied step."""
import gmpy2 as g

F = g.mpfr


def _dot(x, y):
    return sum((u*v for u,v in zip(x,y)), F(0))


class Riccati:
    def __init__(self, pb, obs):
        self.obs = obs
        self.n = pb.dims
        self.pb = pb if pb.job.get("rc_analytic")=="1" else None
        self.q,self.p0,self.pump,self.fd = (abs(pb.scalar(pb.job[key])) for key in
                                              ("rc_q","rc_p0","rc_turn","gn_fd"))
        if not self.p0 or (not self.pb and not self.fd):
            raise ValueError("TRS_Riccati needs P0 and finite-difference step > 0")
        self.p = [[self.p0 if i==j else F(0) for i in range(self.n)] for j in range(self.n)]

    def turn(self):
        for i in range(self.n):
            self.p[i][i] += self.pump

    def step(self, advance, x, h, k, target, reference=None):
        # For Benettin, update covariance on the reference orbit, then apply
        # the same gain to the displaced orbit.
        center = x if reference is None else reference
        predicted = advance(center,h,k)
        if self.pb:
            # Same midpoint approximation as the native analytic observer.
            pb,n = self.pb,self.n
            mid = tuple((u+v)/2 for u,v in zip(center,predicted))+(F(0),)*(n*n-n)
            flat = pb._kernel(True).step(mid,pb._values(pb.params),h,F(0))
            a = [flat[i:i+n] for i in range(0,n*n,n)]
            jac = [[F(i==j)+h*row[j]+h*h/2*_dot(row,col) for j,col in enumerate(zip(*a))]
                   for i,row in enumerate(a)]
        else:
            cols = []
            for j,v in enumerate(center):
                delta = self.fd*max(F(1),abs(v))
                other = list(center)
                other[j] += delta
                image = advance(other,h,k)
                cols.append([(u-w)/delta for u,w in zip(image,predicted)])
            jac = list(zip(*cols))
        fp = [[_dot(row,col) for col in self.p] for row in jac]
        n,o = self.n,self.obs
        p = self.p
        for i in range(n):
            for j in range(i,n):
                p[i][j] = p[j][i] = _dot(fp[i],jac[j]) + (self.q*abs(h) if i==j else F(0))
        observed = p[o][:]
        inv = 1/(observed[o]+1/abs(h))
        gain = [v*inv for v in observed]
        for i in range(n):
            for j in range(i,n):
                p[i][j] = p[j][i] = p[i][j]-gain[i]*observed[j]
        if reference is not None:
            predicted = advance(x,h,k)
        residual = target[o]-predicted[o]
        return tuple(v+w*residual for v,w in zip(predicted,gain))

    def mahalanobis(self, master, slave):
        # Forward substitution in the Cholesky factor of P.
        l = [row[:] for row in self.p]
        y = []
        for i,row in enumerate(l):
            for j in range(i+1):
                d = row[j]-_dot(row[:j],l[j][:j])
                if i==j and d<=0:
                    return F("nan")
                row[j] = g.sqrt(d) if i==j else d/l[j][j]
            y.append((master[i]-slave[i]-_dot(row,y))/row[i])
        return _dot(y,y)


class GaussNewton:
    def __init__(self, pb, obs, advance, progress):
        self.o,self.h,self.advance,self.progress = obs,pb.a["h"],advance,progress
        self.fd = abs(pb.scalar(pb.job["gn_fd"]))
        self.k = int(pb.job["gn_k"])
        self.iterations = int(pb.job["gn_iters"])
        size = pb.ratio(abs(pb.scalar(pb.job["gn_bank_time"])),self.h)
        width = max(2,int(pb.job["gn_p"]))
        self.width = min(width,pb.window)
        self.hidden = [j for j in range(pb.dims) if j!=obs]
        if not self.hidden or not self.fd or not 1<=self.k<=8 or self.iterations<0:
            raise ValueError("Check GN_observer dimension, K, iterations and finite-difference step")
        if pb.window<3 or size<max(width,pb.window) or size*pb.dims>16777216:
            raise ValueError("GN_observer needs a window of 3 or more and a matching bank (up to 16777216 values)")
        x = tuple(pb.scalar(pb.job["bank_"+str(i)]) if "bank_"+str(i) in pb.job else v+1
                  for i,v in enumerate(pb.initial))
        self.bank = []
        for i in range(pb.transient+size):
            if i>=pb.transient: self.bank.append(x)
            if i+1<pb.transient+size: x = advance(x,self.h,i)

    def candidates(self, window):
        nearby = []
        p,o = self.width,self.o
        for start in range(len(self.bank)-p+1):
            if start%256==0 and not self.progress(0):
                raise RuntimeError("Cancelled")
            dist = sum(((self.bank[start+i][o]-window[i][o])**2 for i in range(p)),F(0))
            if len(nearby)==self.k and dist>=nearby[-1][0]: continue
            near = next((i for i,(_,b) in enumerate(nearby) if abs(b-start)<p),None)
            if near is not None:
                if dist>=nearby[near][0]: continue
                nearby.pop(near)
            nearby.append((dist,start))
            nearby.sort()
            del nearby[self.k:]
        for _,start in nearby:
            x = list(self.bank[start])
            x[o] = window[0][o]
            yield x

    def evaluate(self, x, window, start, with_jac):
        n = len(self.hidden)
        # Incremental QR via Givens rotations of [J | residual].
        r = [[F(0)]*(n+1) for _ in range(n)]
        cols,delta = [],[]
        if with_jac:
            for j in self.hidden:
                v = x[:]
                delta.append(self.fd*max(F(1),abs(x[j])))
                v[j] += delta[-1]
                cols.append(v)
        cost = F(0)
        try:
            for i,ref in enumerate(window[1:]):
                x = self.advance(x,self.h,start+i)
                residual = ref[self.o]-x[self.o]
                cost += residual*residual
                if not with_jac: continue
                cols = [self.advance(v,self.h,start+i) for v in cols]
                row = [(v[self.o]-x[self.o])/d for v,d in zip(cols,delta)]+[residual]
                for j,t in enumerate(r):
                    if not row[j]: continue
                    rad = g.hypot(t[j],row[j])
                    c,s = t[j]/rad,row[j]/rad
                    t[j] = rad
                    for k in range(j+1,n+1):
                        t[k],row[k] = c*t[k]+s*row[k],c*row[k]-s*t[k]
        except ArithmeticError:
            return F("inf"),r
        return cost,r

    def estimate(self, window, start, estimator, threshold, error2):
        scale = max(F(1),max(abs(v[self.o]) for v in window))
        tol = (4*g.exp2(1-g.get_context().precision)*scale)**2*(len(window)-1)
        def norm(v):
            return g.sqrt(error2(window[0],v))
        best = F("inf")
        for initial in self.candidates(window):
            x = initial
            hit = 0 if norm(x)<=threshold else None
            cost,r = self.evaluate(x,window,start,True)
            used = 0
            while used<self.iterations and g.is_finite(cost) and cost>tol:
                n = len(r)
                cutoff = F("1e-14")*max(abs(row[i]) for i,row in enumerate(r))
                if any(abs(row[i])<=cutoff for i,row in enumerate(r)): break
                d = [F(0)]*n
                for i in reversed(range(n)):
                    d[i] = (r[i][-1]-_dot(r[i][i+1:n],d[i+1:]))/r[i][i]
                for half in range(8):
                    trial = x[:]
                    for j,v in zip(self.hidden,d): trial[j] += v/(1<<half)
                    if self.evaluate(trial,window,start,False)[0]<cost: break
                else: break
                x = trial
                cost,r = self.evaluate(x,window,start,True)
                used += 1
                if hit is None and norm(x)<=threshold: hit = used
            if cost<best:
                best,state,base,steps,first = cost,x,initial,used,hit
                if best<=tol: break
        if not g.is_finite(best): return F("nan")
        if estimator==1: return F(self.iterations if first is None else first)
        if estimator>=4:
            ratio = norm(state)/norm(base)
            if estimator==4: return ratio
            return g.log10(ratio)/(max(1,steps) if estimator==6 else 1)
        total = F(0)
        for i,ref in enumerate(window[:-1]):
            if i: state = self.advance(state,self.h,start+i-1)
            e = error2(ref,state)
            total += e
        rms = g.sqrt(total/(len(window)-1) if estimator==0 else e)
        return min(F(3),g.log10(max(threshold,rms)))
