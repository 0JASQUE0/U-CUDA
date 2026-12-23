# Windows PowerShell 5.1 and PowerShell 7. All files are disposable fixtures.
$ErrorActionPreference = 'Stop'
$cleanup = Join-Path $PSScriptRoot 'clear_results.ps1'
$savedLocal = $env:LOCALAPPDATA
$savedMcp = $env:U_CUDA_MCP_OUTPUT
$temp = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$testDir = Join-Path $temp ('ucuda-cleanup-' + [guid]::NewGuid().ToString('N'))
$link = $null

function New-TestResult([string]$path) {
    $dir = [IO.Directory]::CreateDirectory($path)
    [IO.File]::WriteAllText("$path\job.txt", "method=trajectory`nnative=1`n")
    [IO.File]::WriteAllText("$path\meta.json", '{"complete":true,"config":{"native":"1"}}')
    [IO.File]::WriteAllText("$path\result.csv", "i,j,x,y,value,aux,class,third`n0,0,0,0,0,0,0,0")
    return $dir.FullName
}

try {
    $env:LOCALAPPDATA = $testDir
    $env:U_CUDA_MCP_OUTPUT = "$testDir\mcp"
    $root = "$testDir\U-CUDA\Precision"
    $old = New-TestResult "$root\native-100-99999999-1"
    [IO.File]::WriteAllText("$old\populations.csv", "node,population")
    $mcp = New-TestResult "$env:U_CUDA_MCP_OUTPUT\Precision\native-100-99999999-2"
    $live = New-TestResult "$root\native-100-$PID-3"
    $user = New-TestResult "$root\native-100-99999999-4"
    [IO.File]::WriteAllText("$user\export.csv", 'keep')
    $mixed = New-TestResult "$root\native-100-99999999-5"
    [IO.Directory]::CreateDirectory("$mixed\extra") | Out-Null
    $recent = New-TestResult "$root\native-100-99999999-6"
    $invalid = New-TestResult "$root\native-100-99999999-7"
    [IO.File]::WriteAllText("$invalid\meta.json", '{"complete":false}')
    $outside = New-TestResult "$testDir\outside"
    $cache = "$root\cache.cubin"
    [IO.File]::WriteAllText($cache, 'keep')
    Get-ChildItem -LiteralPath $testDir -Recurse | ForEach-Object {
        $_.LastWriteTimeUtc = [datetime]::UtcNow.AddDays(-40)
    }
    [IO.File]::SetLastWriteTimeUtc("$recent\result.csv", [datetime]::UtcNow)
    $link = "$root\native-100-99999999-8"
    New-Item -ItemType Junction -Path $link -Target $outside | Out-Null

    $expected = (Get-ChildItem -LiteralPath $old | Measure-Object -Property Length -Sum).Sum
    if (@(& $cleanup -OlderThanDays 90).Count -ne 0) { throw 'Incorrect age threshold' }
    $preview = @(& $cleanup)
    if ($preview.Count -ne 1 -or $preview[0].Bytes -ne $expected -or !(Test-Path -LiteralPath $old)) {
        throw 'Incorrect preview'
    }
    & $cleanup -Apply | Out-Null
    if (Test-Path -LiteralPath $old) { throw 'Expired result remains' }
    foreach ($path in @($mcp, $live, $user, $mixed, $recent, $invalid, $outside, $link)) {
        if (!(Test-Path -LiteralPath "$path\result.csv")) { throw "Touched $path" }
    }
    if (!(Test-Path -LiteralPath $cache)) { throw 'Touched cache' }
    'Precision cleanup tests passed'
} finally {
    $env:LOCALAPPDATA = $savedLocal
    $env:U_CUDA_MCP_OUTPUT = $savedMcp
    if ($link -and [IO.Directory]::Exists($link)) { [IO.Directory]::Delete($link) }
    if ((Test-Path -LiteralPath $testDir) -and (Resolve-Path -LiteralPath $testDir).ProviderPath -eq $testDir) {
        Remove-Item -LiteralPath $testDir -Recurse -Force
    }
}
