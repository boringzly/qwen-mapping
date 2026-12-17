# Start the project-only loopback helper for this login. No installation or startup changes.
[CmdletBinding()]
param([switch]$OpenBrowser)
$ErrorActionPreference='Stop'
$project=Split-Path -Parent $PSScriptRoot
$dir=Join-Path $project 'runs/dashboard'
$exe=(Get-Command pwsh.exe).Source
if (-not (Test-Path -LiteralPath (Join-Path $dir 'review/index.html'))) {throw 'First sync the private review page.'}
$port=[Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
    Where-Object {$_.Port -eq 17869 -and $_.Address.ToString() -eq '127.0.0.1'}
if (-not $port) {
    $job=Start-Process -FilePath $exe -ArgumentList @('-NoProfile','-NoLogo','-NonInteractive','-File','scripts/Review-Server.ps1') `
        -WindowStyle Hidden -WorkingDirectory $project -PassThru -RedirectStandardOutput (Join-Path $dir 'bridge.log') `
        -RedirectStandardError (Join-Path $dir 'bridge-error.log')
    Write-Output "Local review process $($job.Id)"
    Start-Sleep -Seconds 2
    if ($job.HasExited) {throw 'Local service failed. Check runs/dashboard/bridge-error.log.'}
}
$base = 'http://127.0.0.1:17869'
$health = Invoke-RestMethod "$base/health" -TimeoutSec 5
if ($health -cnotmatch '^QwenReview-[a-f0-9]{64}$') {throw 'Another service occupies the local address.'}
# A manual launcher in the private workspace, never a login/startup task.
$launcher=Join-Path $dir 'Open-Dashboard.cmd'
$command='@echo off'+"`r`n"+'if exist "'+$exe+'" ("'+$exe+'" -NoProfile -File "%~dp0..\..\scripts\Start-Review.ps1" -OpenBrowser) else (pwsh.exe -NoProfile -File "%~dp0..\..\scripts\Start-Review.ps1" -OpenBrowser)'+"`r`n"
if (-not $OpenBrowser) {[IO.File]::WriteAllText($launcher,$command,[Text.Encoding]::ASCII)}
Write-Output "$base/"
if ($OpenBrowser) {Start-Process -FilePath "$base/"}
