param(
    [string]$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path,
    [string]$Out = "$PSScriptRoot\bin",
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$build = Join-Path $Repo 'build\headless'
if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    $locator = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = & $locator -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $env:Path = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;$env:Path"
}
$argsConfigure = @('-G','Visual Studio 17 2022','-A','x64','-DU_CUDA_BUILD_GUI=OFF','-DBUILD_TESTING=OFF')
if ($Force) { $argsConfigure += '--fresh' }
cmake -S $Repo -B $build @argsConfigure
if ($LASTEXITCODE) { throw 'CMake configure failed' }
cmake --build $build --config Release --target ucuda_run --parallel 4
if ($LASTEXITCODE) { throw 'ucuda_run build failed' }
New-Item -ItemType Directory -Force $Out | Out-Null
Copy-Item -Path "$build\bin\Release\ucuda_run.exe","$build\bin\Release\*.dll" -Destination $Out -Force
Copy-Item -LiteralPath "$build\bin\Release\kernels" -Destination $Out -Recurse -Force
"built: $Out\ucuda_run.exe"
