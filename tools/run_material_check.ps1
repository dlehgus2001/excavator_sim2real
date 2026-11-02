param(
    [ValidateSet('eval','smoke')][string]$Mode = 'eval',
    [ValidateSet('brick')][string]$Material = 'brick',
    [string]$Resume = '',
    [string]$Out = 'runs/material_eval',
    [int]$Steps = 0,
    [int]$Episodes = 1,
    [int]$SmokeCount = 0,
    [int]$TimeoutSec = 0,
    [switch]$Gui
)
# Timeout only this newly launched validation tree; require a fresh JSON pass.
$ErrorActionPreference = 'Stop'
if ($Steps -eq 0) { $Steps = if ($Mode -eq 'eval') { 600 } else { 8 } }
if ($TimeoutSec -eq 0) { $TimeoutSec = if ($Mode -eq 'eval') { 3600*$Episodes+60 } else { 240 } }
$repo = Split-Path -Parent $PSScriptRoot
$outPath = [IO.Path]::GetFullPath((Join-Path $repo $Out))
if ($outPath.Contains('"') -or $Resume.Contains('"') -or $TimeoutSec -lt 40 -or $Steps -lt 1) { throw 'Invalid validation arguments' }
if ($Mode -eq 'eval' -and -not $Resume) { throw 'Evaluation requires -Resume' }
New-Item -ItemType Directory -Force -Path $outPath | Out-Null
$summaryPath = Join-Path $outPath 'summary.json'
if ($Mode -eq 'eval') {
    $commandText = 'C:\isaacsim\python.bat learning\eval_brick_box_ppo.py --episodes ' + $Episodes + ' --max-episode-steps ' + $Steps + ' --resume "' + $Resume + '" --out "' + $summaryPath + '"'
} else {
    $commandText = 'C:\isaacsim\python.bat sim_isaac\smoke_material.py --steps ' + $Steps + ' --out "' + $outPath + '"'
    if ($SmokeCount -gt 0) { $commandText += ' --smoke-count ' + $SmokeCount }
    if ($Resume) {
        $commandText += ' --resume "' + $Resume + '"'
    }
}
$commandText += ' --material ' + $Material + ' --max-wall-s ' + ($TimeoutSec-30)
if (-not $Gui) { $commandText += ' --headless' }
$started = Get-Date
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
$summary = $null
if (Test-Path -LiteralPath $summaryPath) {
    try { $summary = Get-Content -LiteralPath $summaryPath -Raw | ConvertFrom-Json; $summaryPassed = $summary.status -eq 'passed' } catch { $summaryPassed = $false }
}
$status = [ordered]@{command=$commandText;timed_out=$timedOut;exit_code=if ($process.HasExited) {$process.ExitCode} else {$null};summary_passed=$summaryPassed;elapsed_s=((Get-Date)-$started).TotalSeconds}
$status | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outPath 'process_status.json') -Encoding utf8
if (-not $summaryPassed -and ($null -eq $summary -or $summary.status -ne 'failed')) {
    @{status='failed';training=$false;optimizer_steps=0;error='Validation process ended without a passed summary';process=$status} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $summaryPath -Encoding utf8
}
$status | ConvertTo-Json
if ($timedOut -or $process.ExitCode -ne 0 -or -not $summaryPassed) { exit 1 }
