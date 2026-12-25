# Only aggregate metrics and a verified private gallery are read into the local view.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Connect,[Parameter(Mandatory)][string]$Dir)
$ErrorActionPreference='Stop'
# Background pwsh can decode ssh output using a legacy console code page.
# Transport the JSON as ASCII, including the class names and paired comparisons.
function ConvertFrom-MapPanelPayload([string]$Value) {
    $strict=[Text.UTF8Encoding]::new($false,$true)
    $strict.GetString([Convert]::FromBase64String($Value)) | ConvertFrom-Json -AsHashtable
}
$d=ConvertFrom-MapPanelPayload ((& $Connect -Command "base64 -w0 work/runs/maps-v1/progress.json") -join '')
if($d.train -ne '1c710786b5b3ae3d28af8e5177eea81574d0da8c478d685537b1fa067ca6a02c' -or
    $d.joint.tiles.small_miss -ne 875 -or $d.settings.Count -ne 22){throw 'Invalid transfer study'}
$guideCommand=@'
cd work/runs/maps-v1
if test -s STUDY/progress.json; then
    base64 -w0 STUDY/progress.json
    printf '\n'
    sha256sum STUDY/plan.json
    if test -s STUDY/metrics.json; then sha256sum STUDY/metrics.json; fi
fi
'@
foreach($trialName in 'guided','guide180'){
    $guided=(& $Connect -Command ($guideCommand.Replace('STUDY',$trialName))) -join "`n"
    if(!$guided){continue}
    $trialSize=if($trialName -eq 'guided'){20}else{180}
    $methodCount=if($trialName -eq 'guided'){3}else{5}
    $lines=$guided -split '\r?\n' | Where-Object { $_ }
    $g=ConvertFrom-MapPanelPayload $lines[0]
    if($g.parent -ne $d.joint.tiles.sha256 -or $g.flux -ne 'e7b7dc27f91deacad38e78976d1f2b499d76a294' -or
        $g.n -lt 1 -or $g.n -gt $trialSize -or $lines[1] -ne "$($g.plan)  $trialName/plan.json"){throw 'Invalid guided trial'}
    if($g.rows -and ($g.n -ne $trialSize -or $g.rows.Count -ne $methodCount -or $lines[2] -ne "$($g.metrics)  $trialName/metrics.json")){
        throw 'Incomplete guided metrics'
    }
    $d[$trialName]=$g
}
$aligned=(& $Connect -Command @'
cd work/runs/maps-v1
if test -s aligned/status.json; then
    base64 -w0 aligned/status.json
    printf '\n'
    sha256sum aligned/plan.json
    if test -s aligned/scores.json; then sha256sum aligned/scores.json; fi
fi
'@) -join "`n"
if($aligned){
    $lines=$aligned -split '\r?\n' | Where-Object { $_ }
    $a=ConvertFrom-MapPanelPayload $lines[0]
    $totals=@{encode=9100;train=9104;validation=500;complete=1000}
    if($a.train -ne $d.train -or $a.val -ne 'f455395b6e430baeab576db476e8801ba4c9a4a92106e262c0c065ce73544f72' -or
       $a.total -ne $totals[$a.stage] -or $a.n -lt 1 -or $a.n -gt $a.total -or
       $lines[1] -ne "$($a.plan)  aligned/plan.json"){throw 'Changed aligned study'}
    if($a.stage -eq 'complete' -or $a.rows){
        if($a.stage -ne 'complete' -or $a.n -ne 1000 -or $a.rows.Count -ne 2 -or
           $lines[2] -ne "$($a.scores)  aligned/scores.json"){throw 'Incomplete aligned metrics'}
    }
    $d.aligned=$a
}
$detail=(& $Connect -Command @'
cd work/runs/maps-v1
if test -s land-detail/status.json; then
    base64 -w0 land-detail/status.json
    printf '\n'
    sha256sum land-detail/plan.json
    if test -s land-detail/scores.json; then sha256sum land-detail/scores.json; fi
fi
'@) -join "`n"
if($detail){
    $lines=$detail -split '\r?\n' | Where-Object { $_ }
    $b=ConvertFrom-MapPanelPayload $lines[0]
    $totals=@{train=9104;validation=500;complete=1000}
    if($b.train -ne $d.train -or $b.val -ne $d.aligned.val -or
       $b.total -ne $totals[$b.stage] -or $b.n -lt 1 -or $b.n -gt $b.total -or
       $b.plan -ne 'bb3bf72cd776153aef41072aff149211d6c66c688346255a538bce8303d54b4a' -or
       $lines[1] -ne "$($b.plan)  land-detail/plan.json"){throw 'Changed detail experiment'}
    if($b.stage -eq 'complete' -or $b.rows){
        if($b.stage -ne 'complete' -or $b.n -ne 1000 -or $b.rows.Count -ne 2 -or
           $lines[2] -ne "$($b.scores)  land-detail/scores.json"){throw 'Incomplete detail evaluation'}
    }
    $d.landDetail=$b
}
$auditPath=Join-Path $PSScriptRoot '../docs/ALIGNED_AUDIT.json'
if($d.aligned.stage -eq 'complete' -and (Test-Path -LiteralPath $auditPath)){
    $alignedAudit=[IO.File]::ReadAllText($auditPath)|ConvertFrom-Json -AsHashtable
    if($alignedAudit.scores -ne $d.aligned.scores -or $alignedAudit.train -ne $d.train -or
       $alignedAudit.val -ne $d.aligned.val -or $alignedAudit.n -ne 1000 -or
       $alignedAudit.unique -ne 500 -or $alignedAudit.groups -ne 79 -or
       $alignedAudit.labels.Count -ne 11){throw 'Invalid aligned results'}
    $d.alignedAudit=$alignedAudit
    $hash='7fd52f8eb7f1688f0aac8e1a69d45c73d26488fa1dbb1bebbb471016722988e0'
    $dest=Join-Path $Dir 'private-aligned.json'
    if(!(Test-Path -LiteralPath $dest) -or (Get-FileHash -LiteralPath $dest).Hash -ne $hash){
        $tmp="$dest.$PID.tmp"
        try{
            & $Connect -Download work/runs/maps-v1/private-aligned.json -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $hash){throw 'Aligned examples changed'}
            [IO.File]::Move($tmp,$dest,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $pack=[IO.File]::ReadAllText($dest)|ConvertFrom-Json -AsHashtable
    if($pack.gallery -ne $d.flux.gallery -or $pack.scores -ne $d.aligned.scores -or
       $pack['items'].Count -ne 10){throw 'Examples not aligned'}
    $d.alignedGallery=$pack['items']
}
$registered=(& $Connect -Command @'
cd work/runs/maps-v1
if test -s registered/plan.json; then
    sha256sum registered/plan.json
    find registered -maxdepth 1 -name '[0-9][0-9][0-9][0-9].npz' -type f | wc -l
    if test -s registered/summary.json; then
        sha256sum registered/index.json aligned/scores.json
        base64 -w0 registered/summary.json
    fi
fi
'@) -join "`n"
if($registered){
    $lines=$registered -split '\r?\n' | Where-Object { $_ }
    $digest='1d87c1a7661093302068d2d385a9c20ec908c6d35c6236f7d1dd0a46afd241ca'
    if($lines[0] -ne "$digest  registered/plan.json" -or $lines[1] -notmatch '^\d+$' -or
       [int]$lines[1] -gt 1000 -or $lines.Count -notin @(2,5)){throw 'Different registered panel'}
    $d.registered=@{n=[int]$lines[1]}
    if($lines.Count -eq 5 -and $d.aligned.stage -eq 'complete'){
        $result=ConvertFrom-MapPanelPayload $lines[4]
        if($result.plan -ne $digest -or $result.val -ne $d.aligned.val -or $result.weight -ne $d.joint.tiles.sha256 -or
            $result.n -ne 1000 -or $d.registered.n -ne 1000 -or $result.unique -ne 500 -or $result.groups -ne 79 -or
            $result.reused -ne 200 -or $result.rows.Count -ne 8 -or $result.edits.Count -ne 8 -or
            $result.effects.Count -ne 12 -or $lines[2] -ne "$($result.index)  registered/index.json" -or
            $lines[3] -ne "$($result.maps)  aligned/scores.json" -or $result.maps -ne $d.aligned.scores){
            throw 'Incomplete registered comparison'
        }
        $d.registered=$result
    }
}
$auditFile=Join-Path $PSScriptRoot '../docs/EMPTY_LAND.json'
if(Test-Path -LiteralPath $auditFile){
    $audit=[IO.File]::ReadAllText($auditFile)|ConvertFrom-Json -AsHashtable
    if($audit.train -ne $d.train -or $audit.satellite -ne 'f455395b6e430baeab576db476e8801ba4c9a4a92106e262c0c065ce73544f72' -or
       $audit.rows.tiles.weight -ne $d.joint.tiles.sha256){throw 'Different land comparison'}
    foreach($modelName in 'tiles','direct','semantic','flow','transport'){
        $a=$audit.rows[$modelName]
        $b=$audit.rows[$modelName+'_alt']
        if($a.weight -cnotmatch '^[a-f0-9]{64}$' -or $a.weight -ne $b.weight -or
            $a.empty.Count -ne 10 -or $b.empty.Count -ne 10){throw 'Unmatched wording study'}
    }
    $d.audit=$audit
}
$strataFile=Join-Path $PSScriptRoot '../docs/CHANGE_STRATA.json'
if($d.audit -and (Test-Path -LiteralPath $strataFile)){
    $s=[IO.File]::ReadAllText($strataFile)|ConvertFrom-Json -AsHashtable
    if($s.val -ne '1f3f64b8d8269c786d6bc650acb1314b254dc8b26ff40ddd1b28e7fe659ade83' -or
       $s.n -ne 22248 -or $s.rows.tiles.small_miss -ne 875){throw 'Different change study'}
    foreach($modelName in 'tiles','semantic','transport'){
        $r=$s.rows[$modelName]
        if($r.weight -ne $d.audit.rows[$modelName].weight -or
           $r.blank+$r.disjoint -ne $r.small_miss -or 875+$r.lost-$r.gained -ne $r.small_miss -or
           $r.empty_fp+$r.small_fp+$r.larger_fp -ne $r.fp){throw 'Inconsistent change strata'}
    }
    $d.strata=$s.rows
}
$supportFile=Join-Path $PSScriptRoot '../docs/SAM_SUPPORT.json'
if($d.confirmed -and (Test-Path -LiteralPath $supportFile)){
    $a=[IO.File]::ReadAllText($supportFile)|ConvertFrom-Json -AsHashtable
    $s=$a.support
    if($a.train -ne $d.train -or $a.teacher -ne 'a71395983151cdeefb21aa4cdfa181f21abc737d33ca15bf69f1af9313c91556' -or
       $s.tiles -ne 4096 -or $s.nonempty -ne $d.confirmed.nonempty -or $s.pixels -ne $d.confirmed.pixels -or
       $s.used_tiles -gt $s.nonempty -or $s.distinct_pixels -gt $s.pixels -or $a.classes.Count -ne 10 -or
       ($a.classes.Values.queries|Measure-Object -Sum).Sum -ne 8192 -or
       ($a.classes.Values.pixels|Measure-Object -Sum).Sum -ne $s.distinct_pixels+$s.both_pixels){
        throw 'Unexpected SAM support'
    }
    $d.samSupport=$a
}
$raw=$d|ConvertTo-Json -Depth 30 -Compress
$gallery='[]'
if($d.flux){
    if($d.flux.n -notin @(20,200) -or $d.flux.protocol.flux -ne 'e7b7dc27f91deacad38e78976d1f2b499d76a294' -or
       $d.flux.protocol.sha -ne $d.train -or $d.flux.gallery -cnotmatch '^[a-f0-9]{64}$'){throw 'Different map experiment'}
    $dest=Join-Path $Dir 'private-maps.json'
    if(!(Test-Path -LiteralPath $dest) -or (Get-FileHash -LiteralPath $dest).Hash -ne $d.flux.gallery){
        $tmp="$dest.$PID.tmp"
        try {
            & $Connect -Download work/runs/maps-v1/flux/gallery.json -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $d.flux.gallery){throw 'Changed map gallery'}
            [IO.File]::Move($tmp,$dest,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $gallery=[IO.File]::ReadAllText($dest)
    if(($gallery|ConvertFrom-Json -AsHashtable).Count -ne 10){throw 'Incomplete map gallery'}
} elseif($d.maps -gt 0) {
    $listing = & $Connect -Command @'
cd work/runs/maps-v1/flux
for i in 0 20 40 60 80 100 120 140 160 180; do
    if test -s "$i.counts.json" && test -s "gallery$i.json"; then sha256sum "gallery$i.json"; fi
done
'@
    $items = foreach ($line in (($listing -join "`n") -split '\r?\n')) {
        if(!$line){continue}
        if($line -cnotmatch '^([a-f0-9]{64})\s+gallery(0|20|40|60|80|100|120|140|160|180)\.json$'){throw 'Invalid map preview'}
        $hash=$Matches[1]
        $i=$Matches[2]
        $dest=Join-Path $Dir "private-map-preview-$i.json"
        if(!(Test-Path -LiteralPath $dest) -or (Get-FileHash -LiteralPath $dest).Hash -ne $hash){
            $tmp="$dest.$PID.tmp"
            try {
                & $Connect -Download "work/runs/maps-v1/flux/gallery$i.json" -Destination $tmp
                if((Get-FileHash -LiteralPath $tmp).Hash -ne $hash){throw 'Map preview digest changed'}
                [IO.File]::Move($tmp,$dest,$true)
            } finally {
                if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
            }
        }
        $one=[IO.File]::ReadAllText($dest)
        $case=$one|ConvertFrom-Json -AsHashtable
        if(!$case.image -or !$case.label -or !$case.truth -or $case.masks.Count -ne 5 -or $case.maps.Count -ne 2 -or $case.raw.Count -ne 2){throw 'Incomplete preview'}
        $one
    }
    $gallery='['+($items -join ',')+']'
}
$view=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'map_panel.html'))
return $view.Replace('__MAP_DATA__',$raw.Replace('<','\u003c')).Replace('__MAP_EXAMPLES__',$gallery.Replace('<','\u003c')).Replace('__MAP_STATUS__',$(if($d.done){'done'}else{'running'}))
