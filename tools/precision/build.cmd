@echo off
setlocal
if "%~2"=="" exit /b 2
set "OUT=%~f2"
set "ARCH=%1"
if not "%ARCH%"=="75" if not "%ARCH%"=="89" if not "%ARCH%"=="120" exit /b 2
if not defined TL_INCLUDE goto missing_header
if not exist "%TL_INCLUDE%\tlfloat\tlfloat.hpp" goto missing_header
if not defined CUDA135 set "CUDA135=%CUDA_PATH%"
if not exist "%CUDA135%\bin\nvcc.exe" (
    echo Set CUDA135 or CUDA_PATH to the CUDA 13.5 toolkit directory. 1>&2
    exit /b 4
)
if not defined VS26 set "VS26=%ProgramFiles%\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
call "%VS26%" || exit /b 4
if not "%VisualStudioVersion%"=="18.0" exit /b 4
if not "%VSCMD_ARG_TGT_ARCH%"=="x64" exit /b 4
set "CUDA_PATH=%CUDA135%"
set "PATH=%CUDA135%\bin;%CUDA135%\bin\x64;%CUDA135%\nvvm\bin;%CUDA135%\nvvm\bin\x64;%PATH%"
if not exist "%OUT%" mkdir "%OUT%"
pushd "%OUT%" || exit /b 5
set "TEMP=%OUT%"
set "TMP=%TEMP%"
nvcc --version
nvcc --version | findstr /L /C:"V13.5.79" >nul || exit /b 6
cl
nvcc -std=c++20 --shared -O3 --ftz=false --fmad=false --prec-div=true --prec-sqrt=true --expt-relaxed-constexpr -Xcompiler=/Zc:preprocessor -arch=sm_%ARCH% -I"%TL_INCLUDE%" -Xptxas=-v "%~dp0precision.cu" -lnvrtc -o precision_cuda.dll || exit /b 7
for %%b in (128 256) do (
    nvcc -std=c++20 -rdc=true --cubin -O3 --ftz=false --fmad=false --prec-div=true --prec-sqrt=true --expt-relaxed-constexpr -Xcompiler=/Zc:preprocessor -arch=sm_%ARCH% -I"%TL_INCLUDE%" -DKRS_BITS=%%b "%~dp0cuda_wide.cu" -o "wide%%b.cubin" || exit /b 8
)
for %%f in (nvrtc64_130_0.dll nvrtc-builtins64_135.dll nvJitLink_130_0.dll) do copy /Y "%CUDA135%\bin\x64\%%f" . >nul || exit /b 9
popd
exit /b 0

:missing_header
echo Set TL_INCLUDE to the directory containing tlfloat\tlfloat.hpp. 1>&2
exit /b 3
