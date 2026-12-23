# Preview completed desktop jobs. Only -Apply removes files.
[CmdletBinding()]
param(
    [ValidateRange(1, 36500)][int]$OlderThanDays = 30,
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
if ($env:LOCALAPPDATA -notmatch '^[A-Za-z]:[\\/]') { throw 'Expected an absolute local LOCALAPPDATA path' }
$root = [IO.DirectoryInfo]::new("$env:LOCALAPPDATA\U-CUDA\Precision")
if (!$root.Exists) { return }
for ($parent = $root; $parent; $parent = $parent.Parent) {
    if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Linked path: $parent" }
}

$cutoff = [datetime]::UtcNow.AddDays(-$OlderThanDays)
$active = (Get-Process).Id
$known = @(
    'job.txt', 'meta.json', 'result.csv', 'status.txt', 'progress.txt',
    'body.cpp', 'ref_body.cpp', 'adaptive_source.cpp', 'ref_adaptive_source.cpp',
    'vectors.csv', 'state.csv', 'peaks.csv', 'adaptive.csv', 'classification.csv',
    'network.csv', 'populations.csv', 'synchrony.csv', 'metrics.csv', 'metrics_full.csv', 'steps.csv', 'errors.csv',
    'error_summary.csv', 'adaptive_performance.csv', 'trace.csv', 'trajectories.csv',
    'trajectory_peaks.csv', 'trajectory_adaptive.csv'
)
$total = 0L
:jobs foreach ($job in $root.EnumerateDirectories('native-*')) {
    if ($job.Name -cnotmatch '^native-[0-9]+-([1-9][0-9]{0,9})-[1-9][0-9]*$') { continue }
    if ($active -contains $Matches[1] -or $job.LastWriteTimeUtc -ge $cutoff -or
        ($job.Attributes -band [IO.FileAttributes]::ReparsePoint)) { continue }
    try {
        $files = $job.GetFileSystemInfos()
        foreach ($file in $files) {
            if ($file -isnot [IO.FileInfo] -or $file.LastWriteTimeUtc -ge $cutoff -or
                ($file.Attributes -band [IO.FileAttributes]'ReparsePoint, ReadOnly') -or
                $file.Name -cnotin $known) {
                continue jobs
            }
        }
        if ('job.txt' -cnotin $files.Name -or 'meta.json' -cnotin $files.Name -or 'result.csv' -cnotin $files.Name) { continue }
        $path = $job.FullName
        $meta = Get-Content -LiteralPath "$path\meta.json" -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($meta.complete -isnot [bool] -or !$meta.complete -or $meta.config.native -ne '1' -or
            'native=1' -cnotin (Get-Content -LiteralPath "$path\job.txt" -Encoding UTF8) -or
            (Get-Content -LiteralPath "$path\result.csv" -TotalCount 1) -cne 'i,j,x,y,value,aux,class,third') { continue }
        $bytes = ($files | Measure-Object -Property Length -Sum).Sum
        if ($Apply) {
            # Never recursively remove a directory, even if a new entry appeared.
            foreach ($file in $files) { $file.Delete() }
            $job.Delete()
        }
        $total += $bytes
        [pscustomobject]@{ Bytes = $bytes; Directory = $job.FullName }
    } catch {
        Write-Warning "$job - $($_.Exception.Message)"
    }
}
if ($Apply) { Write-Host "Removed $total bytes" }
else { Write-Host "Preview of $total bytes. Run with -Apply to remove." }
