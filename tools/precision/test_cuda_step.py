"""Check the GPU implementation against the same trusted KRS used by the CPU."""
import unittest
import gmpy2 as g

from cuda_step import CudaStep
from test_compiled_step import _BODY


class CudaStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.steps={b:CudaStep(b,35,_BODY) for b in (32,64,128,256)}
        cls.initial=(1,)*35

    def test_numeric_limits_and_exact_input(self):
        for bits,step in self.steps.items():
            with self.subTest(bits=bits),g.ieee(bits) as c:
                v=step.step(self.initial,(3,-1),"1."+"0"*33+"1",0)
                self.assertEqual(v[0],g.mpfr("1."+"0"*64+"1")-1)
                self.assertEqual(v[1],g.mpfr("0.10000000000000000000000000001"))
                self.assertEqual(v[2],g.sqrt(2))
                self.assertLessEqual(abs(v[3]-g.sin(g.const_pi())),g.mul_2exp(g.mpfr(1),5-2*c.precision))
                self.assertEqual(v[4],g.exp(1))
                self.assertEqual(v[5],g.mul_2exp(g.mpfr(1),1-c.precision))
                unit=g.mul_2exp(g.mpfr(1),c.emin-1)
                self.assertEqual(v[6:10],(unit,0,2*unit,0))
                self.assertEqual(v[10],g.next_below(g.mpfr("inf")))
                self.assertTrue(g.is_signed(v[11]))
                self.assertEqual(v[12],6)
                self.assertEqual(v[13],g.mpfr("1."+"0"*33+"1")-1)
                self.assertEqual(v[14],g.mpfr("123456789012345678901234567890"))
                self.assertGreater(sum(step.ms),0)

    def test_implicit_nonlinear_time_and_stride(self):
        for bits,step in self.steps.items():
            with self.subTest(bits=bits),g.ieee(bits) as c:
                h=g.mpfr(".125")
                data=step.series(self.initial,(1,16),h,2,8,2)
                self.assertEqual(len(data),4)
                self.assertEqual(data[-1][-1],35)
                self.assertEqual(data[-1][1],2+7*h)
                x=g.mpfr(1)
                for i in range(8):
                    x=2*x/(1+g.sqrt(1+4*h*x))
                    if i%2:
                        self.assertLess(abs(x-data[i//2][0]),g.mul_2exp(g.mpfr(1),4-c.precision))

    def test_divergence_between_samples_and_bad_source(self):
        for bits,step in self.steps.items():
            with self.subTest(bits=bits),self.assertRaises(ArithmeticError):
                step.series(self.initial,(4,0),1,0,2,2,maximum=5)
        with self.assertRaisesRegex(RuntimeError,"CUDA KRS compilation failed"):
            CudaStep(32,4,"bad_syntax(")
