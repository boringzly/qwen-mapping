# PowerShell 7. Keep the private asset directory outside Git and verify the complete archive.
[CmdletBinding()]
param([switch]$LabelsOnly)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$connect = Join-Path $project 'runs/handoff/Connect-Project.ps1'
$destination = Join-Path $project 'runs/dashboard/review'
New-Item -ItemType Directory -Force -Path $destination | Out-Null
$filename = if ($LabelsOnly) {'labels.tar'} else {'review.tar'}
$remote = "work/runs/adaptive-v1/review/$filename"
$archive = Join-Path $project "runs/dashboard/$filename"
$digest = (& $connect -Command "sha256sum $remote").Split(' ')[0]
if ($digest -notmatch '^[a-f0-9]{64}$') {throw 'Missing private archive'}
& $connect -Download $remote -Destination $archive
if ((Get-FileHash -LiteralPath $archive).Hash -ne $digest) {throw 'Transfer digest mismatch'}
$listing = tar.exe -tf $archive
if ($LASTEXITCODE -or $listing.Count -ne 225 -or
    ($listing | Where-Object {$_ -notmatch '^(?:index[.]html|rgb/[0-9a-f]{64}[.]png)$'})) {
    throw 'Unexpected review assets'
}
$stage = Join-Path $project ("runs/dashboard/import-"+[Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
tar.exe -xf $archive -C $stage
if ($LASTEXITCODE) {throw 'Archive extraction failed'}
New-Item -ItemType Directory -Force -Path (Join-Path $destination 'rgb') | Out-Null
foreach ($name in $listing) {
    if ($name -ne 'index.html') {
        [IO.File]::Move((Join-Path $stage $name),(Join-Path $destination $name),$true)
    }
}
[IO.File]::Move((Join-Path $stage 'index.html'),(Join-Path $destination 'index.html'),$true)
. (Join-Path $PSScriptRoot 'Review-Bridge.ps1')
Set-ReviewBridge -Dashboard (Split-Path -Parent $destination)
Remove-Item -LiteralPath (Join-Path $stage 'rgb')
Remove-Item -LiteralPath $stage
& (Join-Path $PSScriptRoot 'Sync-Dashboard.ps1')
Write-Output (Join-Path $destination 'index.html')
