# Offline test of the save path in a throwaway directory. No interaction with real votes.
$ErrorActionPreference='Stop'
$fixture=Join-Path ([IO.Path]::GetTempPath()) ('review-store-'+[Guid]::NewGuid().ToString('N'))
. (Join-Path $PSScriptRoot 'Review-Server.ps1') -Dashboard $fixture
$key='1234567890abcdef1234'
$batch=@{inventory=('0'*64);index=@{$key='train'}}
try {
    function Send-Fixture([long]$time,[string]$grade,[string]$id=$key) {
        $entry=@{grade=$grade;tags=@();prefs=@();modified=$time}
        $body=@{version=1;inventory=$batch.inventory;records=@{$id=$entry}}|ConvertTo-Json -Depth 8
        $result=Save-ReviewRecords $body|ConvertFrom-Json -AsHashtable
        return $result.records[$key].grade
    }
    if ((Send-Fixture 0 'old') -ne 'old') {throw 'Unable to recover previous review'}
    if ((Send-Fixture 100 'new') -ne 'new') {throw 'Edit was lost'}
    if ((Send-Fixture 0 'stale') -ne 'new') {throw 'Stale tab overwrote review'}
    $refused=$false
    try {Send-Fixture 101 'invalid' ('a'*20)}catch{$refused=$true}
    if (-not $refused) {throw 'Unknown ID accepted'}
    if ((Get-Content -LiteralPath (Join-Path $dir 'history.jsonl')).Count -ne 2) {throw 'Revision drift'}
    Write-Output 'Storage test passed'
} finally {
    $listener.Close()
    foreach ($name in @('history.jsonl','reviews.json')) {
        $path=Join-Path $dir $name
        if (Test-Path -LiteralPath $path) {Remove-Item -LiteralPath $path}
    }
    if ((Get-ChildItem -LiteralPath $dir -Force | Measure-Object).Count -eq 0) {Remove-Item -LiteralPath $dir}
    if ((Get-ChildItem -LiteralPath $fixture -Force | Measure-Object).Count -eq 0) {Remove-Item -LiteralPath $fixture}
}
