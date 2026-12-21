@echo off
setlocal
rem Windows x64. Usage: bundle.cmd 89 path\to\new-build
if "%~2"=="" exit /b 2
set "OUT=%~f2"
if exist "%OUT%" exit /b 3
if not defined TL_PY set "TL_PY=python"
if not defined CUDA135 set "CUDA135=%CUDA_PATH%"
if not defined TL_INCLUDE goto missing_license
if not exist "%TL_INCLUDE%\LICENSE.txt" goto missing_license
set "PRECISION_DLL_ROOT=%OUT%\dll"
set "PATH=%CUDA135%\bin\x64;%CUDA135%\bin;%PATH%"
"%TL_PY%" -B -c "import PyInstaller,gmpy2; assert PyInstaller.__version__=='6.16.0' and gmpy2.version()=='2.3.2' and gmpy2.mpfr_version()=='MPFR 4.2.2'" || exit /b 4
call "%~dp0build.cmd" %1 "%PRECISION_DLL_ROOT%" || exit /b 5
"%TL_PY%" -B -m unittest discover -s "%~dp0." -p "test_*.py" || exit /b 7
"%TL_PY%" -B -c "import gmpy2,pathlib;print(pathlib.Path(gmpy2.__file__).resolve().parent.parent)" >"%OUT%\site.txt" || exit /b 13
set /p SITE=<"%OUT%\site.txt"
if not exist "%SITE%\gmpy2.libs\mpfr.lib" exit /b 13
"%TL_PY%" -m PyInstaller --clean --console --noupx --copy-metadata gmpy2 --onedir --contents-directory precision_runtime --name ucuda-precision --distpath "%OUT%" --workpath "%OUT%\build" --specpath "%OUT%" --add-binary "%PRECISION_DLL_ROOT%\precision_cuda.dll;." ^
  --add-binary "%PRECISION_DLL_ROOT%\nvrtc64_130_0.dll;." --add-binary "%PRECISION_DLL_ROOT%\nvrtc-builtins64_135.dll;." --add-binary "%PRECISION_DLL_ROOT%\nvJitLink_130_0.dll;." ^
  --add-data "%PRECISION_DLL_ROOT%\wide*.cubin;." --add-data "%~dp0cuda_*.cuh;." ^
  --add-data "%~dp0compiled_numb.hpp;." --add-data "%~dp0vector_driver.hpp;." ^
  --add-data "%~dp0..\..\libs\domain\include\ucuda\domain\configCUDA.h;kernels" ^
  --add-data "%~dp0..\..\resources\kernels\ucuda_adaptive.cuh;kernels" --add-data "%~dp0..\..\resources\kernels\ucuda_bdf.cuh;kernels" ^
  --add-data "%SITE%\gmpy2\mpfr.h;gmpy2" --add-data "%SITE%\gmpy2\gmp.h;gmpy2" --add-data "%SITE%\gmpy2.libs\mpfr.lib;gmpy2.libs" "%~dp0runner.py" || exit /b 8
copy "%TL_INCLUDE%\LICENSE.txt" "%OUT%\ucuda-precision\precision_runtime\TLFloat-LICENSE.txt" >nul || exit /b 9
mkdir "%OUT%\smoke" || exit /b 10
(echo mode=quad_full&echo steps=2)>"%OUT%\smoke\job.txt"
"%OUT%\ucuda-precision\ucuda-precision.exe" "%OUT%\smoke" || exit /b 11
"%TL_PY%" -B -c "import json,sys; from pathlib import Path; m=json.loads(Path(sys.argv[1]).read_bytes()); assert m['complete'] and m['rows']==2 and m['io_bits']==128; print(m['device'])" "%OUT%\smoke\meta.json" || exit /b 12
mkdir "%OUT%\vector" || exit /b 14
(echo mode=octuple_full&echo scheme=Test&echo dims=4&echo nparams=0&echo x3=1&echo h=1&echo duration=2&echo method=trajectory&echo model=custom&echo native=1&echo vector=1&echo backend=cuda)>"%OUT%\vector\job.txt"
echo X[3] += h*X[3];>"%OUT%\vector\body.cpp"
"%OUT%\ucuda-precision\ucuda-precision.exe" "%OUT%\vector" --compiled-krs || exit /b 15
"%TL_PY%" -B -c "import csv,json,sys; from pathlib import Path; p=Path(sys.argv[1]); m=json.loads((p/'meta.json').read_bytes()); assert m['complete'] and m['gpu_ms']>0 and m['device'].startswith('CUDA ') and float(list(csv.DictReader((p/'vectors.csv').open()))[-1]['v3'])==2" "%OUT%\vector" || exit /b 16
exit /b 0

:missing_license
echo Set TL_INCLUDE to the directory containing tlfloat\tlfloat.hpp and LICENSE.txt. 1>&2
exit /b 3
