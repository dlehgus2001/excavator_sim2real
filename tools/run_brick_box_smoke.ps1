param(
    [string]$Out = 'runs/brick_box_smoke',
    [int]$SmokeCount = 0,
    [int]$Steps = 12,
    [int]$TimeoutSec = 240,
    [switch]$Gui
)
# External process-tree timeout also covers asset fetch and app startup/shutdown.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$outPath = [IO.Path]::GetFullPath((Join-Path $repo $Out))
if ($outPath.Contains('"')) { throw 'Invalid output path' }
New-Item -ItemType Directory -Force -Path $outPath | Out-Null
$commandText = 'C:\isaacsim\python.bat sim_isaac\smoke_brick_box.py --policy all --steps ' + $Steps + ' --max-wall-s ' + ($TimeoutSec-30) + ' --out "' + $outPath + '"'
if (-not $Gui) { $commandText += ' --headless' }
if ($SmokeCount -gt 0) { $commandText += ' --smoke-count ' + $SmokeCount }
$started = Get-Date
$summaryPath = Join-Path $outPath 'summary.json'
@{status='starting';command=$commandText} | ConvertTo-Json | Set-Content -LiteralPath $summaryPath -Encoding utf8
$process = Start-Process -FilePath $env:ComSpec -ArgumentList '/d','/c',$commandText -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $outPath 'stdout.log') -RedirectStandardError (Join-Path $outPath 'stderr.log')
$null = $process.Handle
$timedOut = $false
while (-not $process.WaitForExit(1000)) {
    if (((Get-Date)-$started).TotalSeconds -ge $TimeoutSec) {
        $timedOut = $true
        & taskkill.exe /PID $process.Id /T /F | Out-Null
        break
    }
}
$process.Refresh()
$summaryPassed = $false
if (Test-Path -LiteralPath $summaryPath) {
    try { $summaryPassed = (Get-Content -LiteralPath $summaryPath -Raw | ConvertFrom-Json).status -eq 'passed' } catch { $summaryPassed = $false }
}
$status = [ordered]@{ command=$commandText; timed_out=$timedOut; exit_code=if ($process.HasExited) {$process.ExitCode} else {$null}; summary_passed=$summaryPassed; elapsed_s=((Get-Date)-$started).TotalSeconds }
$status | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outPath 'process_status.json') -Encoding utf8
$status | ConvertTo-Json
if ($timedOut -or $process.ExitCode -ne 0 -or -not $summaryPassed) { exit 1 }
