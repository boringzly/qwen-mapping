# PowerShell 7. Only the selected training positions leave this workstation.
[CmdletBinding()]
param([string]$Directory = (Join-Path (Split-Path $PSScriptRoot) 'runs/dashboard/feedback'))
$ErrorActionPreference = 'Stop'
$file = Join-Path $Directory 'base-private.jsonl'
$index = Join-Path $Directory 'index-private.json'
$feedback = Join-Path $Directory 'reviews.json'
$hash = (Get-FileHash -LiteralPath $file).Hash.ToLowerInvariant()
if ($hash -ne '8439edd6867bfc343616abc5712192176b9b5eb5c27bc85cc9479eac739d9511') {throw 'Wrong base manifest'}
$rows = [IO.File]::ReadAllLines($file) | ConvertFrom-Json -AsHashtable
$exclude = @{}
$prefer = @{}
if (Test-Path -LiteralPath $feedback) {
    $data = Get-Content -LiteralPath $feedback -Raw -Encoding utf8 | ConvertFrom-Json -AsHashtable
    if ($data.inventory -ne (Get-FileHash -LiteralPath $index).Hash) {throw 'Review inventory mismatch'}
    $cases = Get-Content -LiteralPath $index -Raw -Encoding utf8 | ConvertFrom-Json -AsHashtable
    foreach ($case in $cases) {
        if ($case.mode -ne 'train' -or $case.split -ne 'train') {continue}
        $row = $rows[$case.index]
        if ($row.id -cne $case.id -or $row.split -ne 'train') {throw 'Wrong case position'}
        $record = $data.records[$case.key]
        if ($record.grade -in @('建议剔除','需复核') -or $record.tags.Count) {
            $exclude[$row.source_id] = $true
        } elseif ($record.grade -eq '可用') {
            $prefer[$row.source_id] = $true
        }
    }
}
$pool = @{}
for ($i = 0; $i -lt $rows.Count; $i++) {
    $row = $rows[$i]
    if ($row.split -ne 'train' -or -not $row.source_id) {throw 'Non-training or untraceable record'}
    if ($exclude.ContainsKey($row.source_id)) {continue}
    $task = [string]$row.dataset
    if (-not $pool.ContainsKey($task)) {$pool[$task] = @{}}
    $id = $row.source_id
    if (-not $pool[$task].ContainsKey($id)) {
        $key = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes("object-v1/$id")))
        $pool[$task][$id] = [pscustomobject]@{Key=$key;Priority=[int](!$prefer.ContainsKey($id));Indices=@()}
    }
    $pool[$task][$id].Indices += $i
}
$selection = [Collections.Generic.List[int]]::new()
foreach ($task in $pool.Keys) {
    $budget = switch ($task) {
        '1' {300}
        'cd' {3300}
        '3' {1200}
        '22' {480}
        {$_ -in '16','30','32','35'} {200}
        default {160}
    }
    $left = $budget
    foreach ($unit in ($pool[$task].Values | Sort-Object Priority,Key)) {
        if ($left -eq 0) {break}
        if ($unit.Indices.Count -le $left) {
            foreach ($i in $unit.Indices) {$selection.Add($i)}
            $left -= $unit.Indices.Count
        }
    }
    if ($left -and $task -notin 'cd','1') {throw "Insufficient replay samples in $task"}
}
$selection.Sort()
$used = @{}
foreach ($i in $selection) {$used[$rows[$i].source_id]=$true}
if (@($exclude.Keys | Where-Object {$used.ContainsKey($_)}).Count) {throw 'Excluded source leaked'}
$payload = [ordered]@{base=$hash;indices=$selection.ToArray()} | ConvertTo-Json -Compress
[IO.File]::WriteAllText((Join-Path $Directory 'replay-private.json'), $payload, [Text.UTF8Encoding]::new($false))
$included = @($prefer.Keys | Where-Object {$used.ContainsKey($_)}).Count
Write-Output "Replay instructions $($selection.Count), preferred sources used $included, excluded sources $($exclude.Count)"
