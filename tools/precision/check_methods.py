"""Independent per-coordinate checks of all stock and sample custom schemes.

Run with the same Python environment as bundle.cmd. The only source of C++
bodies is the local vector_codegen_test executable built from this repository.
"""
import argparse
import concurrent.futures
import csv
from decimal import Decimal
from pathlib import Path
import shutil
import subprocess
import tempfile
from unittest.mock import patch

import runner

MODES = ("float","double","quad_full","octuple_full")


def check_basins(source):
    """Compare every exported value and adaptive counter against the full CUDA series."""
    import vector_analysis
    from vector_problem import VectorProblem
    description = (source/"info.txt").read_text(encoding="utf-8").strip()
    result = [source.name.split("-")[-1],description,"quad_full"]
    try:
        job = runner.read_job(source)
        # A large probe threshold exposes the sampled final coordinate, even
        # on short decay problems that otherwise all have the no-peak label.
        job.update(method="basins",backend="cuda",axis="x0",axis2="x1",n="3",
                   lo="-0.8",hi="0.8",lo2="-0.1",hi2="0.1",fp_eps="0.5",eps="0.01")
        def run(name):
            folder=source/name
            folder.mkdir()
            for file in ("body.cpp","adaptive_source.cpp"):
                shutil.copyfile(source/file,folder/file)
            (folder/"job.txt").write_text("".join(f"{k}={v}\n" for k,v in job.items()),encoding="utf-8")
            meta=runner.execute(folder,compiled_krs=True)
            if meta["rows"]!=9 or meta["bits"]!=128 or not meta["gpu_ms"]:
                raise ValueError("Incomplete Quad CUDA grid")
            return meta
        with patch.object(vector_analysis,"_compact_basins",return_value=False):
            old=run("full")
        with patch.object(VectorProblem,"sample_batches",side_effect=AssertionError("Unexpected fallback")):
            new=run("compact")
        files=["result.csv"]+(["adaptive.csv"] if job["adaptive"]=="1" else [])
        for file in files:
            if (source/"full"/file).read_bytes()!=(source/"compact"/file).read_bytes():
                raise ValueError("Output differs in "+file)
        return result+["pass","","cuda",old["gpu_ms"],new["gpu_ms"],old["wall_ms"],new["wall_ms"]]
    except Exception as exc:
        return result+["failed",str(exc)[:1800].replace("\n"," "),"cuda","","","",""]


def check(source, mode, backend="cpu", refine=False):
    source = Path(source)
    description = (source/"info.txt").read_text(encoding="utf-8").strip()
    case = source.name.split("-")[-1]
    result = [case,description,mode]
    try:
        folder = source/(mode+"-half" if refine else mode)
        folder.mkdir()
        for filename in ("adaptive_source.cpp","body.cpp"):
            shutil.copyfile(source/filename,folder/filename)
        text = (source/"job.txt").read_text(encoding="utf-8")
        text+="\nbackend="+backend+"\n"
        if refine:
            text=text.replace("h=0.01\n","h=0.005\n").replace("stride=1\n","stride=2\n")
        (folder/"job.txt").write_text(text.replace("mode=quad_full","mode="+mode),encoding="utf-8")
        config = runner.read_job(folder)
        meta = runner.execute(folder,compiled_krs=True)
        if backend=="cuda" and not (meta["device"].startswith("CUDA ") and meta["gpu_ms"]>0
                                    and meta["raw_gpu_sha256"] and meta["kernel_ms"]):
            raise ValueError("No executed CUDA kernel")
        if backend=="cpu" and meta["device"]!="CPU MPFR":
            raise ValueError("Expected the MPFR reference")
        if meta["bits"]!=runner.MODES[mode] or meta["io_bits"]!=meta["bits"] or meta["rows"]!=10:
            raise ValueError("Format or output length mismatch")
        with (folder/"vectors.csv").open(newline="") as out,(source/"reference.txt").open(newline="") as ref:
            rows, expected = list(csv.DictReader(out)),list(csv.reader(ref))[1:]
        if len(rows)!=10 or len(expected)!=11:
            raise ValueError("Incomplete vector output")
        error=Decimal(0)
        for k,r in enumerate(rows):
            if int(r["i"])!=k or abs(Decimal(r["x"])-Decimal(expected[k][0])) > Decimal("1e-7"):
                raise ValueError("Time grid mismatch")
            for axis in range(4):
                value=Decimal(r["v"+str(axis)])
                if not value.is_finite(): raise ValueError("Nonfinite state")
                error=max(error,abs(value-Decimal(expected[k][1+axis])))
        # At h=.01, forward Euler has ~4.14e-4 global truncation error at .09.
        # Adaptive Euler with step doubling advances the two-half-step solution.
        if config["scheme"]=="map": limit=Decimal(0)
        elif config["adaptive"]=="1" and config["bdf_fixed"]!="1":
            limit=Decimal("1e-4" if int(config["order"])==1 else "1e-5")
        else: limit=Decimal("5e-4" if int(config["order"])<=1 else "1e-5")
        if config["adaptive"]=="1":
            with (folder/"adaptive.csv").open(newline="") as f:
                stats=next(csv.DictReader(f))
            if int(stats["accepted"])<=0: raise ValueError("No accepted steps")
        # For a fixed second-order method a coarse truncation error near
        # the bound must converge quadratically AND pass at half step.
        if not refine and config["adaptive"]=="0" and int(config["order"])==2 and error>limit:
            fine=check(source,mode,backend,True)
            if fine[3]=="pass" and Decimal("3.4")*Decimal(fine[4])<=error<=Decimal("4.6")*Decimal(fine[4]):
                fine[6]="h=0.005, stride=2, error at h=0.01: "+str(error)
                return fine
        return result+["pass" if error<=limit else "accuracy",str(error),str(limit),"",backend,meta["gpu_ms"],meta["wall_ms"]]
    except Exception as exc:
        return result+["failed","","",str(exc)[:1800].replace("\n"," "),backend,"",""]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("generator",type=Path)
    parser.add_argument("report",type=Path)
    parser.add_argument("--backend",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--only",type=int,nargs="+")
    parser.add_argument("--modes",choices=MODES,nargs="+",default=MODES)
    parser.add_argument("--quad-basins",action="store_true",help="Compare the two CUDA Quad basin paths")
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)/"cases"
        subprocess.run([args.generator.resolve(),"--emit",root],check=True)
        sources=sorted(root.glob("case-*"),key=lambda path:int(path.name.split("-")[-1]))
        if args.only: sources=[s for s in sources if int(s.name.split("-")[-1]) in args.only]
        if not sources: raise ValueError("No method fixtures")
        with concurrent.futures.ProcessPoolExecutor(args.workers) as pool, args.report.open("x",encoding="utf-8",newline="") as csvfile:
            writer=csv.writer(csvfile)
            if args.quad_basins:
                writer.writerow(("case","method","mode","status","reason","backend",
                                 "full_gpu_ms","compact_gpu_ms","full_wall_ms","compact_wall_ms"))
                pending=[pool.submit(check_basins,source) for source in sources]
            else:
                writer.writerow(("case","method","mode","status","max_error","limit","reason","backend","gpu_ms","wall_ms"))
                pending=[pool.submit(check,source,mode,args.backend) for mode in args.modes for source in sources]
            failed=0
            for i,job in enumerate(concurrent.futures.as_completed(pending),1):
                row=job.result()
                writer.writerow(row)
                csvfile.flush()
                if row[3]!="pass":
                    print(" ".join(map(str,row))[:400],flush=True)
                    failed+=1
                if i%20==0: print(i,"/",len(pending),"completed",flush=True)
            print(len(pending)-failed,"passed,",failed,"failed")
            return int(failed>0)


if __name__=="__main__":
    raise SystemExit(main())
