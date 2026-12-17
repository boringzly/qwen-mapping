# PowerShell 7, run from the original workstation. Only the aggregate HTML is copied.
[CmdletBinding()]
param([switch]$Watch)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$connect = Join-Path $project 'runs/handoff/Connect-Project.ps1'
if (-not (Test-Path -LiteralPath $connect)) {throw 'The private workstation connection helper is missing.'}
$dir = Join-Path $project 'runs/dashboard'
New-Item -ItemType Directory -Path $dir -Force | Out-Null
$target = Join-Path $dir 'index.html'
$temp = Join-Path $dir "dashboard-$PID.tmp"
$end = [datetime]::UtcNow.AddHours(8)
do {
    try {
        & $connect -Download 'work/runs/dashboard/index.html' -Destination $temp
        $page = [IO.File]::ReadAllText($temp)
        if (-not $page.StartsWith('<!doctype html>') -or -not $page.TrimEnd().EndsWith('</html>') -or
            -not $page.Contains('id="data" type="application/json"')) {throw 'Incomplete dashboard.'}
        [IO.File]::Move($temp, $target, $true)
        if ($page.Contains('data-status="done"')) {break}
    } catch {
        if (-not $Watch) {throw}
        Write-Warning 'Dashboard unavailable, retaining the previous snapshot.'
    } finally {
        if (Test-Path -LiteralPath $temp) {Remove-Item -LiteralPath $temp}
    }
    if ($Watch) {Start-Sleep -Seconds 75}
} while ($Watch -and [datetime]::UtcNow -lt $end)
