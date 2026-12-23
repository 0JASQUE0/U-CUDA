"""Numerical tests for the compiled native solver. Requires VS 2026 x64."""
import ctypes as C
import unittest

import gmpy2 as g

from compiled_step import CompiledStep, _rewrite


# Use the same binary for several small systems to keep the build matrix short.
_BODY = """
if (a[0] == 1) {
    // Implicit Euler for u' = -u^2 by Newton. Explicit time in a second equation.
    numb old = X[0], u = old;
    for (int i=0; i<(int)a[1]; ++i) {
        const numb delta = (u + h*u*u - old) / (1 + 2*h*u);
        u -= delta;
        if (fabs(delta) < std::numeric_limits<numb>::epsilon()) break;
    }
    X[0] = u;
    X[1] = ucuda_t;
    for (int i=2; i<AMOUNTOFX; ++i) X[i] += i*h;
} else if (a[0] == 2) {
    ucmplx Z(X[0],0);
    const numb b = sqrt(3)/6;
    ucmplx h1(h*a[1], h*b), h2(h*(1-a[1]), -h*b);
    Z = (Z + h1*Z) / (1 - h2);
    X[0] = Z.re; X[1] = Z.im;
    X[2] = sin(ucmplx(pi / 2,0)).re;
} else if (a[0] == 3) {
    X[0] = 1.00000000000000000000000000000000000000000000000000000000000000001 - 1;
    X[1] = 0.10000000000000000000000000001;
    X[2] = std::sqrt(2);
    X[3] = std::sin(pi);
    X[4] = euler;
    X[5] = nextafter(1,2) - 1;
    X[6] = std::numeric_limits<numb>::denorm_min();
    X[7] = X[6] / 2;
    X[8] = (X[6]*3) / 2;
    X[9] = X[6] - nextafter(0,1);
    X[10] = std::numeric_limits<numb>::max();
    X[11] = -0.0;
    X[12] = (numb)0x1.8p+2;
    X[13] = h + a[1];
    const long double integer = 123456789012345678901234567890;
    X[14] = integer;
} else if (a[0] == 4) {
    X[0] = 10 - X[0];
} else {
    X[0] = 1 / (a[0]-a[0]);
}
"""

# Integrate y'=-y through both the built-in variable-order BDF and the
# adaptive controller with a custom Heun/Euler pair. Start with a rejected
# trial so that the error control path is exercised, even at 237 bits.
_EXTRA = """
#define UCUDA_AD_LYAPUNOV
#define UCUDA_AD_ALL_CTRL
static int atomicAdd(int* p, int d) { int old=*p; *p+=d; return old; }
#include "ucuda_adaptive.cuh"
#include "ucuda_bdf.cuh"
struct Pair {
    void rhs(const numb* x, const numb*, numb* f) const {
        for (int i=0; i<AMOUNTOFX; ++i) f[i]=-x[i];
    }
    void emb(const numb* x,const numb* f,const numb*,numb h,
             numb* y,numb* error,numb* last,numb*) const {
        for (int i=0; i<AMOUNTOFX; ++i) {
            numb lo = x[i] + h*f[i];
            y[i] = x[i] + h*(f[i]-lo)/2;
            error[i] = y[i] - lo;
            last[i] = -y[i];
        }
    }
};
struct Residual {
    numb result;
    void res(const numb* x, numb, numb* f) { f[0] = -x[0]; }
    void jac(const numb*, numb, numb* j) { j[0] = -1; }
    void emit(int, numb, const numb* y) { result = y[0]; }
    bool cancelled() { return false; }
};
extern "C" UC_EXPORT int check_solver(char* dst) {
    precision_scope guard;
    UcudaAdaptParams P{};
    P.q=1; P.nlo=1; P.ctrl=UCUDA_CTRL_SCIPY; P.emb_rhs=2;
    P.rtol=1e-4; P.h0=1; P.hmax=1; P.span=1;
    P.c[0]=0.9; P.c[1]=0.2; P.c[2]=10;
    Pair K;
    UcudaAdaptState S{};
    numb x[AMOUNTOFX];
    for (int i=0; i<AMOUNTOFX; ++i) { x[i]=1; P.atol[i]=1e-6; }
    ucuda_ad_init(S,K,AMOUNTOFX,x,0,nullptr,P);
    while (S.t < 1 && S.st.nacc < 1000 && !S.diverged)
        ucuda_ad_step(S,K,nullptr,P,1);
    if (S.diverged || S.t!=1 || !S.st.nrej) return -1;
    to_text(S.X[AMOUNTOFX-1],dst);
    Residual F;
    UcudaBdfParams B{};
    B.rtol=1e-5; B.maxk=5;
    UcudaBdfStats st{};
    numb ws[UCUDA_BDF_WS(1)], atol[1]={1e-6};
    int index=1;
    int rows=ucuda_bdf_run(F,1,1,&index,x,atol,B,0,1,0.125,9,0,9,ws,st);
    if (rows!=9 || st.diverged || !st.njac) return -2;
    to_text(F.result,dst+128);
    to_text(ucuda_ad_hmin_auto(1,0)/UCUDA_NUMB_EPS,dst+256);
    return 0;
}
"""


_LYAP_BDF = """
#define UCUDA_AD_LYAPUNOV
#define UCUDA_BDF_DRIVER
#define UCUDA_BDF_NX 3
#define UCUDA_AD_DAE_NX 3
static int atomicAdd(int* p,int d) { int old=*p; *p+=d; return old; }
#include "ucuda_adaptive.cuh"
struct Decay {
    void rhs(const numb* x, const numb*, numb* f) const {
        for (int i=0; i<3; ++i) f[i]=-x[i];
        f[3]=x[3];
    }
    void dprep(const numb*,const numb*,const numb*,const numb*,const numb*,numb,
               numb*,numb* J) const {
        for (int i=0; i<16; ++i) J[i]=0;
        J[0]=J[5]=J[10]=-1; J[15]=1;
    }
};
extern "C" UC_EXPORT int check_lyap(char* dst) {
    precision_scope guard;
    UcudaAdaptParams P{};
    P.rtol=1e-6; P.hmin=1e-8; P.span=0.5;
    for (int i=0; i<4; ++i) P.atol[i]=1e-8;
    const numb x[4]={1,1,1,0};
    const numb eps = KRS_BITS==32 ? 1e-3 : (KRS_BITS==64 ? 1e-8 : 1e-12);
    UcudaAdaptState S{};
    UcudaLyapClones<3> clones{};
    Decay K;
    numb result[3];
    ucuda_ad_init(S,K,4,x,0,nullptr,P);
    if (S.BP.hmin != P.hmin) return -1;
    int status = ucuda_lyap_point<3>(S,K,nullptr,P,clones,false,0,0.1,5,0,eps,0,0,0,result,nullptr);
    if (status!=1) return -2;
    for (int i=0; i<3; ++i) to_text(result[i],dst+128*i);
    return 0;
}
"""


class CompiledTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.steps = {b: CompiledStep(b, 35, _BODY, _EXTRA) for b in (32, 64, 128, 256)}
        cls.initial = (1,) * 35

    def test_rounding_range_and_literals(self):
        for bits, step in self.steps.items():
            with self.subTest(bits=bits), g.ieee(bits) as c:
                v = step.step(self.initial, (3, "-1"), "1."+"0"*33+"1", 0)
                self.assertEqual(v[0], g.mpfr("1."+"0"*64+"1")-1)
                self.assertEqual(v[1], g.mpfr("0.10000000000000000000000000001"))
                self.assertEqual(v[2], g.sqrt(2))
                self.assertEqual(v[3], g.sin(g.const_pi()))
                self.assertEqual(v[4], g.exp(1))
                self.assertEqual(v[5], g.mul_2exp(g.mpfr(1), 1-c.precision))
                unit = g.mul_2exp(g.mpfr(1), c.emin-1)
                self.assertEqual(v[6:10], (unit, 0, unit*2, 0))
                self.assertEqual(v[10], g.next_below(g.mpfr("inf")))
                self.assertTrue(g.is_signed(v[11]))
                self.assertEqual(v[12], 6)
                self.assertEqual(v[13], g.mpfr("1."+"0"*33+"1")-1)
                self.assertEqual(v[14], g.mpfr("123456789012345678901234567890"))

    def test_implicit_series_time_and_stride(self):
        for bits, step in self.steps.items():
            with self.subTest(bits=bits), g.ieee(bits) as c:
                h = g.mpfr("0.125")
                data = step.series(self.initial, (1, 16), h, 2, 8, 2)
                self.assertEqual(len(data), 4)
                self.assertEqual(data[-1][-1], 35)
                self.assertEqual(data[-1][1], 2+7*h)
                self.assertEqual(data[2:], step.series(data[1], (1, 16), h, 2, 4, 2, offset=4))
                x = g.mpfr(1)
                for i in range(8):
                    x = 2*x/(1+g.sqrt(1+4*h*x))
                    if i % 2:
                        self.assertLess(abs(x-data[i//2][0]), g.mul_2exp(g.mpfr(1), 4-c.precision))

    def test_complex_cd(self):
        for bits, step in self.steps.items():
            with self.subTest(bits=bits), g.ieee(bits) as c:
                h = g.mpfr("0.25")
                x, y, z, *_ = step.step(self.initial, (2, "0.5"), h, 0)
                b = h * (g.sqrt(3) / 6)
                den = (1-h/2)**2+b*b
                ulps = g.mul_2exp(g.mpfr(1), 4-c.precision)
                self.assertLess(abs(x - ((1+h/2)*(1-h/2)+b*b)/den), ulps)
                self.assertLess(abs(y + b*h/den), ulps)
                self.assertEqual(z, 1)

    def test_adaptive_heun_euler_and_bdf(self):
        for bits, step in self.steps.items():
            with self.subTest(bits=bits), g.ieee(bits):
                out = C.create_string_buffer(384)
                self.assertEqual(step.lib.check_solver(out), 0)
                for i in (0,128):
                    v = g.mpfr(C.string_at(C.addressof(out)+i))
                    self.assertLess(abs(v-g.exp(-1)), g.mpfr("2e-4"))
                self.assertEqual(g.mpfr(C.string_at(C.addressof(out)+256)), 10)

    def test_divergence_between_samples_and_validation(self):
        for step in self.steps.values():
            with self.assertRaises(ArithmeticError):
                step.series(self.initial, (4,), 1, 0, 2, 2, maximum=8)
            with self.assertRaises(ArithmeticError):
                step.step(self.initial, (5,), 1, 0)
            with self.assertRaises(ValueError):
                step.series(self.initial, (4,), 1, 0, 3, 2)
            with self.assertRaises(ValueError):
                step.step((1,), (1,), 1, 0)

    def test_dae_lyapunov_rectangular_frame_and_bdf_histories(self):
        # Three differential variables, one constrained coordinate. A fresh
        # clone at eps=1e-12 must not pick up a spurious positive exponent.
        for bits in self.steps:
            with self.subTest(bits=bits), g.ieee(bits):
                step = CompiledStep(bits, 4, "", _LYAP_BDF)
                out = C.create_string_buffer(384)
                self.assertEqual(step.lib.check_lyap(out), 0)
                for i in range(3):
                    v = g.mpfr(C.string_at(C.addressof(out)+128*i))
                    self.assertLess(abs(v+1), g.mpfr("0.02" if bits == 32 else "2e-5"))

    def test_scanner_preserves_non_literals(self):
        literals = {}
        s = r'const char* label = "1.25"; X[1] = a[3] * 5e-2f; // 8.5'
        self.assertEqual(_rewrite(s, literals), s.replace("5e-2f", "ucuda_lit[0]"))
        self.assertEqual(list(literals), ["5e-2"])


if __name__ == "__main__":
    unittest.main()
