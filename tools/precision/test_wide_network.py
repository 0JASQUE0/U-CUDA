"""Run both CUDA network paths and compare all recorded IEEE values and statuses."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import runner


MODES = ("quad_full","octuple_full")


class WideNetworkTests(unittest.TestCase):
    def execute(self,mode,schedule,**overrides):
        job = dict(native="1",vector="1",backend="cuda",mode=mode,method="network",model="custom",
                   scheme="Euler",dims="2",nparams="1",n="3",coupling=".33",
                   nodes="0;.3;-.2;.1|0;-.1;.1;.7|0;.2;.6;.3",node_s=".4;.5;.6",
                   edges="0;1;1;0;.3|1;2;1;1;.7|2;0;1;0;.9|1;1;0;1;.02",
                   laws="K*(u0-v0);0|K*(u2-v2)/3;-K*abs(u0+v1)*.1",
                   h=".01",duration=".68",discard=".03",stride="5")
        body = "X[0]+=h*(a[1]+X[1]+ucuda_t); X[1]-=h*a[0]*X[0];"
        if schedule>=0:
            job.update(neural_schedule=str(schedule),pop_start="0,1,3",order_var="0")
        if schedule==3:
            body = "numb x=X[0]; X[0]=a[1]+X[1]+ucuda_t; X[1]=-a[0]*x;"
        job.update(overrides)
        with TemporaryDirectory() as root:
            path = Path(root)
            (path/"job.txt").write_text("".join(f"{k}={v}\n" for k,v in job.items()))
            (path/"body.cpp").write_text(body)
            meta = runner.execute(path,compiled_krs=True)
            self.assertGreater(meta["gpu_ms"],0)
            return {f.name:f.read_bytes() for f in path.glob("*.csv")}

    def compare(self,mode,schedule,**options):
        with patch("cuda_network.samples",return_value=None):
            reference = self.execute(mode,schedule,**options)
        with patch("cuda_step.CudaStep.series_batch",side_effect=AssertionError("host coupling")):
            result = self.execute(mode,schedule,**options)
        self.assertIn("vectors.csv",result)
        self.assertEqual(reference.keys(),result.keys())
        for name,data in reference.items():
            self.assertEqual(data,result[name],name)
        return result

    def test_device_graph_matches_mpfr_coupling(self):
        for mode in MODES:
            for schedule in range(-1,4):
                with self.subTest(mode=mode,schedule=schedule):
                    self.compare(mode,schedule)

    def test_first_divergence_and_missing_samples(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                # The first failing node crosses the limit after the first chunk.
                output = self.compare(mode,-1,maximum="1.6",duration="1.2",discard="0",stride="2")
                self.assertIn(b"nan",output["vectors.csv"])
                with self.assertRaisesRegex(ArithmeticError,"divergence bound"):
                    self.execute(mode,2,maximum=".1")

    def test_transcendental_law_keeps_mpfr(self):
        with patch("cuda_network._run",side_effect=AssertionError("unsupported operation")):
            self.execute("quad_full",0,laws="K*sin(u0-v0);0|0;0",duration=".05")

    def test_multi_block_ring(self):
        n = 67
        edges = "|".join(f"{i};{(i+1)%n};1;0;1" for i in range(n))
        nodes = "|".join(f"0;.{i+1};-.123456789012345678901234567890123456789;.2" for i in range(n))
        for mode in MODES:
            with self.subTest(mode=mode):
                self.compare(mode,3,n=str(n),nodes=nodes,edges=edges,pop_start=f"0,32,{n}",
                             duration=".09",discard="0",stride="3",normalize="0")


if __name__=="__main__":
    unittest.main()
