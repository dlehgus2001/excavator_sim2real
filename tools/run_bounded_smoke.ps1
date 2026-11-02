param(
    [string]$RunArgs = '--headless --tracker ppo --policy runs/tracker_smoke/policy.npz --terrain lidar --max-sim-s 5 --max-wall-min 3',
    [string]$Out = 'runs/isaac_ppo_lidar_smoke',
    [int]$TimeoutSec = 240
)
# Process-level bound covers SimulationApp startup / asset fetch / shutdown hangs.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$outPath = [System.IO.Path]::GetFullPath((Join-Path $repo $Out))
New-Item -ItemType Directory -Path $outPath -Force | Out-Null
$started = Get-Date
$commandText = 'C:\isaacsim\python.bat sim_isaac\run_continuous_excavation.py ' + $RunArgs + ' --out ' + $Out
$process = Start-Process -FilePath $env:ComSpec -ArgumentList '/d','/c',$commandText -WorkingDirectory $repo -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $outPath 'stdout.log') -RedirectStandardError (Join-Path $outPath 'stderr.log')
$null = $process.Handle # Retain the native handle so Windows PowerShell preserves ExitCode.
$timedOut = $false
while (-not $process.WaitForExit(1000)) {
    if (((Get-Date)-$started).TotalSeconds -ge $TimeoutSec) {
        $timedOut = $true
        & taskkill.exe /PID $process.Id /T /F | Out-Null
        break
    }
}
$process.Refresh()
$status = [ordered]@{ command=$commandText; pid=$process.Id; timed_out=$timedOut; exit_code=if ($process.HasExited) {$process.ExitCode} else {$null}; elapsed_s=((Get-Date)-$started).TotalSeconds }
$status | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outPath 'process_status.json') -Encoding utf8
$status | ConvertTo-Json
if ($timedOut -or $process.ExitCode -ne 0) { exit 1 }
