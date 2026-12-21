# Produce an offline comparison for the original workstation only.
[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
$project=Split-Path -Parent $PSScriptRoot
$dir=Join-Path $project 'runs/dashboard'
$run=Join-Path $project 'runs/refine-v1'
function Read-PrivateExampleData([string]$path) {
    [IO.File]::ReadAllText($path) | ConvertFrom-Json -AsHashtable
}
$meeting=Read-PrivateExampleData (Join-Path $run 'private-meeting.json')
$base=Join-Path $dir 'private-extension.json'
$original=Read-PrivateExampleData $base
$week=Read-PrivateExampleData (Join-Path $dir 'private-weekend.json')
$recent=Read-PrivateExampleData (Join-Path $dir 'private-refine.json')
$anchor=(Get-FileHash $base).Hash
if ($week.base -ne $anchor -or $recent.base -ne $anchor -or
    $week.models.joint4 -ne $meeting.weights.joint4 -or
    $recent.models.'joint4-refined' -ne $meeting.weights.'joint4-refined' -or
    $meeting.items.Count -ne 4 -or $meeting.quality.n -ne 3964) {throw 'Different model or validation set'}
$items=@($meeting.items[1],$meeting.items[0],$meeting.items[2],$meeting.items[3])
foreach ($i in 8,0,10,12) {
    $x=$original.items[$i]
    $items+=@{title=$x.name;prompt=$x.prompt;size=$x.size;truth=$x.truth;image=$x.image;
        joint4=$week.predictions.joint4[$i];'joint4-refined'=$recent.predictions.'joint4-refined'[$i]}
}
foreach ($x in $items) {
    if (!$x.truth -or !$x.image -or !$x.joint4 -or !$x.'joint4-refined') {throw 'Missing image or predicted mask'}
}
$data=$items|ConvertTo-Json -Depth 8 -Compress
$template=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'refine_demo.html'))
$dest=Join-Path $run '遥感解译同图演示.html'
[IO.File]::WriteAllText($dest,$template.Replace('__CASES__',$data.Replace('<','\u003c')),[Text.UTF8Encoding]::new($false))
Write-Output $dest
