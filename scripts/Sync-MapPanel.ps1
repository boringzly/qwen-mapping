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
function Test-ChangeComparison($Row,$Prior,$Query,$Historical,[string[]]$Fields) {
    $score=$Row.change
    $passes=$score.small_miss -lt 875
    if($score.areas.small.n -ne 3964 -or $score.areas.tiny.n -ne 803 -or $score.areas.large.n -ne 5681 -or
       $score.small_miss -ne $score.blank+$score.disjoint -or
       $score.fp -ne $score.empty_fp+$score.small_fp+$score.areas.large.fp){throw 'Wrong change split'}
    foreach($field in $Fields){$passes=$passes -and ($score[$field] -le $Historical[$field])}
    if($score.passed -ne $passes){throw 'Incorrect historical comparison'}
    foreach($name in 'vs_control','vs_qwen'){
        $ref=if($name -eq 'vs_control'){$Prior}else{$Query}
        $effect=$Row[$name]
        $none=$true
        foreach($field in $Fields){
            if($score[$field] -ne $ref[$field]+$effect.fp_delta[$field]){throw "Change delta mismatch $name $field"}
            $none=$none -and ($score[$field] -le $ref[$field])
        }
        if($none -ne $effect.fp_no_increase -or
           $score.small_miss -ne $ref.small_miss+$effect.transition.loss[0]-$effect.transition.gain[0] -or
           [Math]::Abs(($score.small-$ref.small)*100-$effect.small[0]) -gt 1e-8 -or
           [Math]::Abs(($score.cd-$ref.cd)*100-$effect.all[0]) -gt 1e-8){throw "Change effect mismatch $name"}
    }
}
function Import-VerifiedColorPreviews([string]$Study,[string]$Hash,[string]$Source,[string[]]$Arms) {
    $paths=@{'land-code-check'='private-code-loss-raw.json';'palette-review'='private-palette-raw.json';'registered-review'='private-registered-raw.json';'path-review'='private-path-review-raw.json'}
    if(!$paths[$Study] -or $Hash -cnotmatch '^[0-9a-f]{64}$'){throw 'Unexpected color preview'}
    $rawFile=Join-Path $Dir $paths[$Study]
    if(!(Test-Path -LiteralPath $rawFile) -or (Get-FileHash -LiteralPath $rawFile).Hash -ne $Hash){
        $tmp="$rawFile.$PID.tmp"
        try{
            & $Connect -Download "work/runs/maps-v1/$Study/private-raw.json" -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $Hash){throw 'Unverified generated color previews'}
            [IO.File]::Move($tmp,$rawFile,$true)
        }finally{
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $rawBundle=[IO.File]::ReadAllText($rawFile)|ConvertFrom-Json -AsHashtable
    if($rawBundle.source -ne $Source -or $rawBundle['items'].Count -ne 10){throw 'Wrong preview source'}
    foreach($i in 0..9){
        foreach($arm in $Arms){
            $image=$rawBundle['items'][$i][$arm]
            if($image -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Invalid map preview'}
            $d.latentDecoded.raw[$i][$arm]=$image
        }
    }
}
function Import-VerifiedMapGallery([string]$Study,[string]$Hash,[string]$Scores,[string[]]$Arms) {
    if($Study -notin 'fusion-sam','land-pyramid-v2','land-support-v2','land-sam-features-v4','land-points','land-registration','land-mixer','land-cross','land-group','land-context-v2','land-lines','land-contrast','land-hierarchy','land-presence','region-presence','land-paths','path-palette','path-reader','land-rivals','land-overlap','registered-reader','generated-reader','map-lines','land-latent','land-code-loss','land-code-check','sam-code-check','latent-projection','palette-guidance-v3','palette-review','registered-review','path-review','map-anchors','map-registration' -or $Hash -cnotmatch '^[0-9a-f]{64}$' -or
       $d.fusionGallery.Count -ne 10){throw 'Invalid map gallery source'}
    $dest=Join-Path $Dir "private-$Study.json"
    if(!(Test-Path -LiteralPath $dest) -or (Get-FileHash -LiteralPath $dest).Hash -ne $Hash){
        $tmp="$dest.$PID.tmp"
        try {
            & $Connect -Download "work/runs/maps-v1/$Study/private-gallery.json" -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $Hash){throw 'Changed private gallery'}
            [IO.File]::Move($tmp,$dest,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $pack=[IO.File]::ReadAllText($dest)|ConvertFrom-Json -AsHashtable
    if($pack.scores -ne $Scores -or $pack.gallery -ne $d.flux.gallery -or $pack['items'].Count -ne 10){
        throw 'Mismatched gallery protocol'
    }
    foreach($i in 0..9){
        $item=$pack['items'][$i]
        if($item.prompt -ne $d.fusionGallery[$i].prompt -or $item.arms.Count -ne $Arms.Count){
            throw 'Unexpected example order'
        }
        foreach($arm in $Arms){
            foreach($field in 'map','mask','errors'){
                if($item.arms[$arm][$field] -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){
                    throw 'Invalid map example'
                }
            }
            $d.fusionGallery[$i].arms[$arm]=$item.arms[$arm]
        }
    }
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
$detailAuditPath=Join-Path $PSScriptRoot '../docs/LAND_DETAIL_AUDIT.json'
if($d.landDetail.stage -eq 'complete' -and $d.alignedAudit -and (Test-Path -LiteralPath $detailAuditPath)){
    $detailAudit=[IO.File]::ReadAllText($detailAuditPath)|ConvertFrom-Json -AsHashtable
    if($detailAudit.scores -ne $d.landDetail.scores -or $detailAudit.reference -ne $d.aligned.scores -or
       $detailAudit.val -ne $d.aligned.val -or $detailAudit.train -ne $d.train -or $detailAudit.n -ne 1000 -or
       $detailAudit.unique -ne 500 -or $detailAudit.groups -ne 79 -or $detailAudit.effects.Count -ne 6 -or
       $detailAudit.labels.Count -ne 11 -or $detailAudit.rows.Count -ne 3){throw 'Invalid land detail audit'}
    $hash='9ab785e3a8bca2f65c0be72331a92f3946824c1bc0b092201397491a0889538e'
    $dest=Join-Path $Dir 'private-land-detail.json'
    if(!(Test-Path -LiteralPath $dest) -or (Get-FileHash -LiteralPath $dest).Hash -ne $hash){
        $tmp="$dest.$PID.tmp"
        try{
            & $Connect -Download work/runs/maps-v1/private-land-detail.json -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $hash){throw 'Changed land detail gallery'}
            [IO.File]::Move($tmp,$dest,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $pack=[IO.File]::ReadAllText($dest)|ConvertFrom-Json -AsHashtable
    if($pack.scores -ne $detailAudit.scores -or $pack.gallery -ne $d.flux.gallery -or
       $pack['items'].Count -ne 10){throw 'Incomplete land detail gallery'}
    foreach($i in 0..9){
        $item=$pack['items'][$i]
        if($item.prompt -ne $d.alignedGallery[$i].prompt -or $item.arms.context.Count -ne 3 -or
           $item.arms.boundary.Count -ne 3){throw 'Different example or missing comparison'}
    }
    $d.detailAudit=$detailAudit
    $d.detailGallery=$pack['items']
}
$fusion=(& $Connect -Command @'
cd work/runs/maps-v1
if test -s land-fusion/plan.json; then
    sha256sum land-fusion/plan.json qwen-land-cache/plan.json
    find qwen-land-cache -maxdepth 1 -name '*.npy' -type f -printf . | wc -c
    if test -s qwen-land-cache/checked.json; then
        base64 -w0 qwen-land-cache/checked.json
        printf '\n'
        sha256sum qwen-land-cache/index.json
        if test -s land-fusion/status.json; then
            base64 -w0 land-fusion/status.json
            printf '\n'
            if test -s land-fusion/scores.json; then
                sha256sum land-fusion/scores.json land-fusion/predictions.json land-fusion/epoch.pt
                base64 -w0 land-fusion/scores.json
                printf '\n'
            fi
        fi
    fi
fi
'@) -join "`n"
if($fusion){
    $lines=$fusion -split '\r?\n' | Where-Object { $_ }
    $plan='e168afb59198cb9df9c4ab3b7c05ede42d2348c38a460e878704d882c7419a22'
    $qplan='bd9781437a8c087740d6935977806847cec3fd6ad8b328d30d0df1a674505f62'
    if($lines[0] -ne "$plan  land-fusion/plan.json" -or $lines[1] -ne "$qplan  qwen-land-cache/plan.json" -or
       $lines[2] -notmatch '^\d+$' -or [int]$lines[2] -gt 9100){throw 'Changed Qwen feature plan'}
    $f=@{stage='encode';n=[int]$lines[2];total=9100}
    if($lines.Count -ge 5){
        $features=ConvertFrom-MapPanelPayload $lines[3]
        if($features.n -ne 9100 -or $f.n -ne 9100 -or $features.plan -ne $qplan -or
           $lines[4] -ne "$($features.index)  qwen-land-cache/index.json"){throw 'Incomplete Qwen features'}
        $f.stage='ready'
    }
    if($lines.Count -ge 6){
        $f=ConvertFrom-MapPanelPayload $lines[5]
        $totals=@{train=9104;validation=500;complete=1000}
        if($f.plan -ne $plan -or $f.val -ne $d.aligned.val -or $f.train -ne $d.train -or
           $f.total -ne $totals[$f.stage] -or $f.n -lt 1 -or $f.n -gt $f.total){throw 'Unexpected fusion status'}
        if($f.stage -eq 'complete' -or $f.rows){
            if($lines.Count -ne 10 -or $f.stage -ne 'complete' -or $f.n -ne 1000 -or
               $lines[6] -ne "$($f.scores)  land-fusion/scores.json"){throw 'Missing fusion metrics'}
            $scores=ConvertFrom-MapPanelPayload $lines[9]
            if($scores.n -ne 1000 -or $scores.unique -ne 500 -or $scores.plan -ne $plan -or
               $lines[7] -ne "$($scores.index)  land-fusion/predictions.json" -or
               $lines[8] -ne "$($scores.weights)  land-fusion/epoch.pt" -or $scores.rows.Count -ne 3 -or
               !$scores.rows.vae -or !$scores.rows.qwen -or !$scores.rows.joint){throw 'Unmatched fusion report'}
            $f.rows=$scores.rows
        }
    }
    $d.landFusion=$f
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
$vote=(& $Connect -Command @'
cd work/runs/maps-v1
if test -s arbitration/plan.json; then
    sha256sum arbitration/plan.json
    if test -s land-fusion-audit.json; then
        sha256sum land-fusion-audit.json private-land-fusion.json
        base64 -w0 land-fusion-audit.json
        printf '\n'
        if test -s arbitration/summary.json; then
            sha256sum registered/summary.json
            base64 -w0 arbitration/summary.json
            printf '\n'
        fi
    fi
fi
'@) -join "`n"
if($vote){
    $lines=@($vote -split '\r?\n' | Where-Object { $_ })
    $trial='3f23d6ede87374c8062bd08c0120363a68966b05ff7f44828c000c7a33ed379a'
    if($lines[0] -ne "$trial  arbitration/plan.json" -or $lines.Count -notin @(1,4,6)){
        throw 'Unverified three-map comparison'
    }
    $d.arbitration=@{plan=$trial}
    if($lines.Count -ge 4 -and $d.landFusion.stage -eq 'complete' -and $d.alignedGallery){
        $a=ConvertFrom-MapPanelPayload $lines[3]
        if($a.scores -ne $d.landFusion.scores -or $a.reference -ne $d.aligned.scores -or
           $a.weights -ne $scores.weights -or $a.val -ne $d.aligned.val -or $a.train -ne $d.train -or
           $a.n -ne 1000 -or $a.unique -ne 500 -or $a.groups -ne 79 -or $a.effects.Count -ne 10 -or
           !$a.effects['joint − vae'] -or !$a.effects['joint − qwen'] -or $a.rows.Count -ne 4 -or
           $a.labels.Count -ne 11 -or $lines[1] -cnotmatch '^([a-f0-9]{64})  land-fusion-audit\.json$'){
            throw 'Invalid three-map audit'
        }
        if($lines[2] -cnotmatch '^([a-f0-9]{64})  private-land-fusion\.json$'){throw 'Missing three-map gallery'}
        $hash=$Matches[1]
        $dest=Join-Path $Dir 'private-land-fusion.json'
        if(!(Test-Path -LiteralPath $dest) -or (Get-FileHash -LiteralPath $dest).Hash -ne $hash){
            $tmp="$dest.$PID.tmp"
            try {
                & $Connect -Download work/runs/maps-v1/private-land-fusion.json -Destination $tmp
                if((Get-FileHash -LiteralPath $tmp).Hash -ne $hash){throw 'Three-map gallery changed'}
                [IO.File]::Move($tmp,$dest,$true)
            } finally {
                if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
            }
        }
        $pack=[IO.File]::ReadAllText($dest)|ConvertFrom-Json -AsHashtable
        if($pack.scores -ne $a.scores -or $pack.gallery -ne $d.flux.gallery -or $pack['items'].Count -ne 10){
            throw 'Unmatched three-map gallery'
        }
        foreach($i in 0..9){
            $item=$pack['items'][$i]
            if($item.prompt -ne $d.alignedGallery[$i].prompt){throw 'Changed three-map instruction'}
            foreach($name in 'vae','qwen','joint'){
                $arm=$item.arms[$name]
                if(!$arm.map -or !$arm.mask -or !$arm.errors){throw 'Missing three-map example'}
            }
        }
        $d.fusionAudit=$a
        $d.fusionGallery=$pack['items']
        if($lines.Count -eq 6 -and $d.registered.rows){
            $t=ConvertFrom-MapPanelPayload $lines[5]
            if($t.plan -ne $trial -or $t.val -ne $a.val -or $t.fusion -ne $a.scores -or
               $lines[1] -ne "$($t.audit)  land-fusion-audit.json" -or $lines[4] -ne "$($t.registered)  registered/summary.json" -or
               $t.routed -ne $d.registered.routed -or $t.n -ne 1000 -or $t.unique -ne 500 -or $t.groups -ne 79 -or
               $t.rows.Count -ne 8 -or $t.edits.Count -ne 8 -or $t.effects.Count -ne 9 -or !$t.effects['ask_sam − ask']){
                throw 'Unverified expert arbitration'
            }
            foreach($k in 'base','sam','qwen','vae','joint','vote','ask','ask_sam'){
                $e=$t.edits[$k]
                if($e.better+$e.worse+$e.equal -ne 1000 -or $e.split -ne $t.edits.joint.split -or
                   $e.split_errors -gt $e.split -or $t.rows[$k].classes.Count -ne 10){throw 'Incomplete expert edits'}
            }
            $d.arbitration=$t
            $dest=Join-Path $Dir 'private-land-vote.json'
            $hash='88dbaf7cd91a0ea3c05f8c02a1891eae966aabe9e4a9b374cba0b0695d7655e0'
            if(!(Test-Path -LiteralPath $dest) -or (Get-FileHash -LiteralPath $dest).Hash -ne $hash){
                $tmp="$dest.$PID.tmp"
                try {
                    & $Connect -Download work/runs/maps-v1/private-land-vote.json -Destination $tmp
                    if((Get-FileHash -LiteralPath $tmp).Hash -ne $hash){throw 'Vote gallery changed'}
                    [IO.File]::Move($tmp,$dest,$true)
                } finally {
                    if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
                }
            }
            $pack=[IO.File]::ReadAllText($dest)|ConvertFrom-Json -AsHashtable
            if($pack.audit -ne 'ecaf2a619e519b139619b4656d0a42de631ef4bfab84b0b2c5a8f4aff960df58' -or
               $pack.gallery -ne $d.flux.gallery -or $pack['items'].Count -ne 10){throw 'Missing vote examples'}
            foreach($i in 0..9){
                $item=$pack['items'][$i]
                if($item.prompt -ne $d.alignedGallery[$i].prompt -or !$item.map -or !$item.mask -or
                   !$item.errors -or !$item.disagreement){throw 'Unmatched vote prompt'}
            }
            $d.voteGallery=$pack['items']
        }
    }
}
$scalePath=Join-Path $PSScriptRoot '../docs/SCALE_SEGMENT_AUDIT.json'
if(Test-Path -LiteralPath $scalePath){
    $a=[IO.File]::ReadAllText($scalePath)|ConvertFrom-Json -AsHashtable
    if((Get-FileHash -LiteralPath $scalePath).Hash -ne '36f935daa340d658099ddcc44bb4e675f2bd416e52fb7d87aaa20973be07aee6' -or
       $a.train_scale -ne $d.train -or $a.val -ne $d.aligned.val -or $a.n -ne 1000 -or $a.groups -ne 79 -or
       $a.unique -ne 500 -or $a.rows.tiles.weights -ne $d.joint.tiles.sha256){throw 'Different 4B validation cohort'}
    $d.scaleSegment=$a
}
$expandedPath=Join-Path $PSScriptRoot '../docs/SCALE_SEGMENT_FULL.json'
if($d.scaleSegment -and (Test-Path -LiteralPath $expandedPath)){
    $a=[IO.File]::ReadAllText($expandedPath)|ConvertFrom-Json -AsHashtable
    $hash=(Get-FileHash -LiteralPath $expandedPath).Hash.ToLower()
    $actual=(& $Connect -Command 'cd work/runs/maps-v1 && sha256sum scale-segment-full.json') -join ''
    if($actual -ne "$hash  scale-segment-full.json" -or $a.val -ne $d.scaleSegment.val -or
       $a.train_scale -ne $d.train -or $a.n -ne 1000 -or $a.groups -ne 79 -or $a.unique -ne 500 -or
       $a.rows.Count -ne 5 -or $a.effects.satellite.Count -ne 7 -or $a.effects.satellite_alt.Count -ne 7){
        throw 'Unverified model comparison'
    }
    foreach($k in 'tiles','expanded','uniform','adapt','adapt_query'){
        $v=$a.rows[$k]
        if($v.satellite.n -ne 1000 -or $v.satellite_alt.n -ne 1000 -or $v.weights -cnotmatch '^[0-9a-f]{64}$' -or
           ($d.scaleSegment.rows[$k] -and $v.weights -ne $d.scaleSegment.rows[$k].weights)){
            throw "Unmatched satellite results $k"
        }
    }
    $d.scaleSegment=$a
}
$scaleChanges=Join-Path $PSScriptRoot '../docs/SCALE_CHANGE_FULL.json'
$specialists=Join-Path $PSScriptRoot '../docs/SPECIALIST_AUDIT.json'
if($d.scaleSegment -and (Test-Path -LiteralPath $scaleChanges) -and (Test-Path -LiteralPath $specialists)){
    $scaleHash='a53b838f1889bbf48ebc6058ca294812a77e4f1fc3d6151c63b9f3beeb721001'
    $teacherHash='0651b8468aaedb151f1aaa0fb9c0e5c68fa46b7cd108d31f0527b484478171e1'
    $screenPlan='e94ddd1680a105495a3852305491b433c517e632c64f36f15212f3915b8a6fec'
    $cmdScreen=@'
cd work/runs/maps-v1
sha256sum scale-change-full.json specialist-audit.json
cd cd-screen 2>/dev/null || exit 0
if test -s status.json; then
    sha256sum plan.json
    base64 -w0 status.json
    printf '\n'
    if test -s inference.json; then
        sha256sum inference.json
        for i in 0 1 2; do
            if test -s progress$i.json; then base64 -w0 progress$i.json; else printf '%s' waiting; fi
            printf '\n'
        done
        sha256sum precision.json
        if test -s scores.json; then
            sha256sum worker{0,1,2}.json
            base64 -w0 scores.json
            printf '\n'
            base64 -w0 precision-report.json
            printf '\n'
        fi
    fi
fi
'@
    $lsScreen=@((& $Connect -Command $cmdScreen) -split '\r?\n' | Where-Object {$_})
    if($lsScreen.Count -notin 2,4,9,14 -or $lsScreen[0] -ne "$scaleHash  scale-change-full.json" -or
       $lsScreen[1] -ne "$teacherHash  specialist-audit.json" -or
       (Get-FileHash -LiteralPath $scaleChanges).Hash -ne $scaleHash -or
       (Get-FileHash -LiteralPath $specialists).Hash -ne $teacherHash){throw 'Changed scale or specialist reference'}
    $a=[IO.File]::ReadAllText($scaleChanges)|ConvertFrom-Json -AsHashtable
    $experts=[IO.File]::ReadAllText($specialists)|ConvertFrom-Json -AsHashtable
    if($a.train_scale -ne $d.train -or $a.val -ne '1f3f64b8d8269c786d6bc650acb1314b254dc8b26ff40ddd1b28e7fe659ade83' -or
       $a.job -ne 'full' -or $a.n -ne 22248 -or $a.rows.Count -ne 5 -or $a.contrasts.Count -ne 10){
        throw 'Different full change audit'
    }
    foreach($k in 'tiles','expanded','uniform','adapt','adapt_query'){
        $row=$a.rows[$k]
        $r=$row.recovery
        $h=$r.common.common
        if($r.weight -ne $d.scaleSegment.rows[$k].weights -or $h.n -ne 707 -or $h.hit+$h.blank+$h.disjoint -ne 707 -or
           $r.small_miss -ne 875+$r.lost-$r.gained -or $row.areas.small.n -ne 3964 -or $r.det -ne $row.detector.f1 -or
           $row.detector.n -ne 2784 -or $row.detector.tp+$row.detector.fn -ne 3736 -or
           $r.fp -ne $r.larger_fp+$r.empty_fp+$r.small_fp){throw 'Unmatched expanded change statistics'}
        if($d.joint[$k] -and $d.joint[$k].state -eq 'complete'){
            foreach($field in 'small_miss','any_empty','medium_empty','large_empty','fp','small_fp','empty_fp','det'){
                if($r[$field] -ne $d.joint[$k][$field]){throw 'Live and audited change scores disagree'}
            }
        }
    }
    $d.scaleChange=$a
    foreach($task in 'land','change'){
        $e=$experts[$task]
        $live=$d.teachers[$task]
        if($live.state -ne 'complete' -or $e.plan.train -ne $d.train -or $e.export.teacher -ne $e.weights -or
           $live.step -ne $e.steps -or $live.total -ne $live.step){throw 'Unexpected specialist state'}
        if($task -eq 'change'){
            if($e.n -ne 22248 -or $e.plan.val -ne $a.val -or $e.export.n -ne 13200){throw 'Wrong temporal split'}
            foreach($k in $e.metrics.Keys){
                if($live[$k] -ne $e.metrics[$k]){throw 'Changed temporal reference'}
            }
        }elseif($e.n -ne 1000 -or $e.plan.val -ne $d.scaleSegment.val -or $e.export.n -ne 9100 -or
                $live.seven[0] -ne $e.metrics.seven[0] -or $live.seven[1] -ne $e.metrics.seven[1]){
            throw 'Changed land reference'
        }
    }
    $d.specialists=$experts
    $private=Join-Path $Dir 'private-change-examples.json'
    $exampleHash='a66b46bbd107bc37e0c8a810b465ffb9abaa03df729522c9b3ec1f3bd9221431'
    if(!(Test-Path -LiteralPath $private) -or (Get-FileHash -LiteralPath $private).Hash -ne $exampleHash){
        $tmp=$private+'.'+[guid]::NewGuid().ToString('N')
        try {
            & $Connect -Download 'work/runs/maps-v1/private-change-examples.json' -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $exampleHash){throw 'Different change examples'}
            [IO.File]::Move($tmp,$private,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $galleryCD=[IO.File]::ReadAllText($private)|ConvertFrom-Json -AsHashtable
    if($galleryCD.weight -ne $experts.change.weights -or $galleryCD['items'].Count -ne 3 -or
       $galleryCD.gallery -ne '4eaa65317af96577c63fecdce6e265188beed43e59574ce809b288f15e76be7b'){
        throw 'Unverified specialist examples'
    }
    foreach($case in $galleryCD['items']){
        if($case.mask -cnotmatch '^data:image/png;base64,iVBORw0KGgo' -or
           $case.comparison -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Missing change example'}
    }
    $d.changeGallery=$galleryCD
    if($lsScreen.Count -ge 4){
        $s=ConvertFrom-MapPanelPayload $lsScreen[3]
        if($lsScreen[2] -ne "$screenPlan  plan.json" -or $s.plan -ne $screenPlan -or $s.total -ne 13200 -or
           $s.n -lt 0 -or $s.n -gt 13200){throw 'Different change filter'}
        $d.screen=@{stage='train';n=$s.n;total=$s.total}
        if($lsScreen.Count -ge 9){
            $inference='4e6695441b27f41a314f4540152416b7d00d8ab0aeb6e4c5b7b90f28cde860ba'
            $precision='3a5421206b2aa0a57ffa952502694bf0a5968a6167872deb7888bbf697d10276'
            if($lsScreen[4] -ne "$inference  inference.json" -or $lsScreen[8] -ne "$precision  precision.json"){
                throw 'Changed filter weights or rounding correction'
            }
            $parts=@(0,0,0)
            foreach($i in 5..7){
                if($lsScreen[$i] -eq 'waiting'){continue}
                $part=ConvertFrom-MapPanelPayload $lsScreen[$i]
                if($part.inference -ne $inference -or $part.n -lt 0 -or $part.n -gt 7416){throw 'Different shard'}
                $parts[$i-5]=$part.n
            }
            $d.screen=@{stage='validation';n=($parts | Measure-Object -Sum).Sum;total=22248;parts=$parts}
        }
        if($lsScreen.Count -eq 14){
            $v=ConvertFrom-MapPanelPayload $lsScreen[12]
            $fix=ConvertFrom-MapPanelPayload $lsScreen[13]
            if($fix.precision -ne $precision -or $fix.inference -ne $inference -or $fix.prior+$fix.new -ne 22248 -or
               $fix.ties -lt 0 -or $fix.shards.Count -ne 3){throw 'Unverified rounding correction'}
            if($v.plan -ne $screenPlan -or $v.inference -ne $inference -or $v.val -ne $a.val -or $v.train -ne $d.train -or
               $v.source -ne $teacherHash -or $v.n -ne 22248 -or $v.rows.Count -ne 6 -or $v.contrasts.Count -ne 11 -or
               $v.rows.tiles.small_miss -ne 875 -or $v.rows.adapt_query.cd -ne $a.rows.adapt_query.recovery.cd){
                throw 'Unmatched temporal filter scores'
            }
            foreach($i in 0..2){
                if($lsScreen[9+$i] -ne "$($v.shards[$i])  worker$i.json" -or $v.shards[$i] -ne $fix.shards[$i]){
                    throw 'Different filter scores'
                }
            }
            if(($parts|Measure-Object -Sum).Sum -ne 22248){throw 'Missing change screen records'}
            $d.screen=@{stage='complete';n=22248;total=22248;parts=$parts;audit=$v;precision=$fix}
            $dispatch=Join-Path $PSScriptRoot '../docs/CHANGE_DISPATCH_AUDIT.json'
            if(Test-Path -LiteralPath $dispatch){
                $h='6cdb3aceb697ccbda66beb08c753e4f5f14d6b7713b47d90d0dba838f24dcc48'
                $plan='141b44af8607f953b9c9c6f97cf0ee17001b979de8c2017f97672a46cadfdc7b'
                $remote=@((& $Connect -Command 'cd work/runs/maps-v1 && sha256sum cd-dispatch/{plan,scores}.json cd-screen/{scores,precision-report}.json') -split '\r?\n'|Where-Object {$_})
                $run=[IO.File]::ReadAllText($dispatch)|ConvertFrom-Json -AsHashtable
                if((Get-FileHash -LiteralPath $dispatch).Hash -ne $h -or $remote.Count -ne 4 -or
                   $remote[0] -ne "$plan  cd-dispatch/plan.json" -or $remote[1] -ne "$h  cd-dispatch/scores.json" -or
                   $remote[2] -ne "$($run.screen)  cd-screen/scores.json" -or $remote[3] -ne "$($run.precision)  cd-screen/precision-report.json" -or
                   (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/CHANGE_SCREEN_AUDIT.json')).Hash -ne $run.screen -or
                   (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/CHANGE_SCREEN_PRECISION.json')).Hash -ne $run.precision -or
                   $run.plan -ne $plan -or $run.n -ne 22248 -or $run.rows.Count -ne 5){throw 'Unverified expert dispatch'}
                $limits='any_empty','medium_empty','large_empty','empty_fp','small_fp','fp'
                foreach($field in $limits+@('cd','small','small_miss','tiny_miss')){
                    if($run.ref[$field] -ne $v.rows.adapt_query[$field]){throw "Different reference $field"}
                }
                foreach($arm in 'raw_agree','joint_agree','rescue','combined','veto'){
                    $row=$run.rows[$arm]
                    $tr=$row.transition
                    $eligible=$row.small_miss -lt 875
                    $none=$true
                    foreach($field in $limits){
                        $eligible=$eligible -and ($row[$field] -le $v.rows.tiles[$field])
                        $none=$none -and ($row[$field] -le $run.ref[$field])
                    }
                    if($row.sources.Count -ne 3 -or ($row.sources|Measure-Object -Sum).Sum -ne 22248 -or
                       $row.small_counts.n -ne 3964 -or $row.large.n -ne 5681 -or
                       $row.small_miss -ne $run.ref.small_miss+$tr.loss[0]-$tr.gain[0] -or
                       $row.passed -ne $eligible -or $row.fp_no_increase -ne $none -or
                       $row.fp -ne $row.small_fp+$row.large.fp+$row.empty_fp){throw "Unmatched dispatch $arm"}
                }
                $d.dispatch=$run
                $progress=@((& $Connect -Command @'
cd work/runs/maps-v1/cd-calibration 2>/dev/null || exit 0
if test -s smoke.json; then
    sha256sum plan.json smoke.json
    stage=features
    if test -s frozen.json; then stage=validation; fi
    printf '%s\n' "$stage"
    for i in 0 1 2; do
        p="$stage$i.json"
        if test -s "$p"; then base64 -w0 "$p"; else printf '%s' waiting; fi
        printf '\n'
    done
fi
'@) -split '\r?\n'|Where-Object {$_})
                if($progress.Count){
                    $calPlan='34e5d90bcbaa4b4d1292c7ea64cbef531522bdc9d29506711c5c220c66767524'
                    if($progress.Count -ne 6 -or $progress[0] -ne "$calPlan  plan.json" -or
                       $progress[1] -ne '425f138117b87baa319ddd14aeafb34ed09cc24762d70841c3b0e91572bcab25  smoke.json' -or
                       $progress[2] -notin 'features','validation'){throw 'Unexpected calibration plan'}
                    $targetN=if($progress[2] -eq 'features'){26400}else{22248}
                    $completedN=0
                    foreach($item in $progress[3..5]){
                        if($item -eq 'waiting'){continue}
                        $v=ConvertFrom-MapPanelPayload $item
                        if($v.plan -ne $calPlan -or $v.n -lt 0 -or $v.n -gt ($targetN/3)){throw 'Calibration count mismatch'}
                        $completedN+=$v.n
                    }
                    $d.calibration=@{stage=$progress[2];n=$completedN;total=$targetN}
                    $calFile=Join-Path $PSScriptRoot '../docs/CHANGE_CALIBRATION_AUDIT.json'
                    $unionFile=Join-Path $PSScriptRoot '../docs/CHANGE_UNION_AUDIT.json'
                    if($progress[2] -eq 'validation' -and $completedN -eq 22248 -and
                        (Test-Path -LiteralPath $calFile) -and (Test-Path -LiteralPath $unionFile)){
                        $list=@((& $Connect -Command 'cd work/runs/maps-v1 && sha256sum cd-calibration/{frozen,scores}.json cd-union/{plan,scores}.json') -split '\r?\n'|Where-Object {$_})
                        $cal=[IO.File]::ReadAllText($calFile)|ConvertFrom-Json -AsHashtable
                        $votes=[IO.File]::ReadAllText($unionFile)|ConvertFrom-Json -AsHashtable
                        $frozen='75dfd1ac982fb9a2d720f5ec9d82a1fb419e30d4c9df4bd096134943e166defa'
                        $reviewPlan='bdb3342f5ae9b4fdf5d4d1cbd261240abee8849bd16562da4dea574f72477a46'
                        $calHash=(Get-FileHash -LiteralPath $calFile).Hash.ToLower()
                        $unionHash=(Get-FileHash -LiteralPath $unionFile).Hash.ToLower()
                        if($list.Count -ne 4 -or $list[0] -ne "$frozen  cd-calibration/frozen.json" -or
                           $list[1] -ne "$calHash  cd-calibration/scores.json" -or
                           $list[2] -ne "$reviewPlan  cd-union/plan.json" -or $list[3] -ne "$unionHash  cd-union/scores.json" -or
                           $cal.plan -ne $calPlan -or $cal.inference -ne $frozen -or $cal.n -ne 22248 -or
                           $cal.ref -ne 'adapt_query' -or $cal.shards.Count -ne 3 -or $votes.plan -ne $reviewPlan -or
                           $votes.calibration -ne $calHash -or $votes.n -ne 22248 -or $votes.val -ne $d.scaleChange.val){
                            throw 'Unverified calibration or union report'
                        }
                        $columns=$limits+@('cd','small','small_miss','tiny_miss')
                        foreach($f in $columns){
                            if($votes.base[$f] -ne $run.ref[$f] -or $cal.base[$f] -ne $run.ref[$f]){
                                throw "Different calibration reference $f"
                            }
                        }
                        foreach($batch in 'seen','fresh'){
                            $answers=$votes.rows[$batch]
                            $registered=$cal.rows[$batch]
                            if($answers.Count -ne 12 -or $registered.Count -ne 9){throw 'Incomplete calibration arms'}
                            foreach($arm in 'raw','region','pixel','joint','union','raw_agree','joint_agree','rescue','combined','veto','union_agree','union_trim'){
                                $metric=$answers[$arm]
                                if($arm -notlike 'union*'){
                                    foreach($f in $columns){
                                        if($metric[$f] -ne $registered[$arm][$f]){throw "Calibration score drift $batch $arm $f"}
                                    }
                                }
                                $eligible=$metric.small_miss -lt 875
                                $none=$true
                                foreach($f in $limits){
                                    $eligible=$eligible -and ($metric[$f] -le $d.joint.tiles[$f])
                                    $none=$none -and ($metric[$f] -le $run.ref[$f])
                                }
                                if($metric.areas.small.n -ne 3964 -or $metric.areas.tiny.n -ne 803 -or
                                   $metric.areas.large.n -ne 5681 -or $metric.fp -ne $metric.empty_fp+$metric.small_fp+$metric.areas.large.fp -or
                                   $metric.passed -ne $eligible -or $metric.fp_no_increase -ne $none -or
                                   $metric.small_miss -ne $run.ref.small_miss+$metric.vs_qwen.loss[0]-$metric.vs_qwen.gain[0] -or
                                   $metric.small_miss -ne $answers.raw.small_miss+$metric.vs_raw.loss[0]-$metric.vs_raw.gain[0]){
                                    throw "Inconsistent calibration accounting $batch $arm"
                                }
                            }
                        }
                        $d.calibration.audit=$votes
                        $component=@((& $Connect -Command @'
cd work/runs/maps-v1/cd-component 2>/dev/null || exit 0
if test -s frozen.json; then
    sha256sum plan.json smoke.json frozen.json
    for i in 0 1 2; do
        file="progress$i.json"
        if test -s "$file"; then base64 -w0 "$file"; else printf waiting; fi
        printf '\n'
    done
fi
'@) -split '\r?\n'|Where-Object {$_})
                        if($component.Count){
                            $sizePlan='57e797a0483d69bf4970aebc12889f9c10b2eda93b7e57632af0a9dd15389edc'
                            if($component.Count -ne 6 -or $component[0] -ne "$sizePlan  plan.json" -or
                               $component[1] -ne '86b7e017880363f8415dfd0dfbc467c609de73651ea6d70e194c26f1c38c3a56  smoke.json' -or
                               $component[2] -ne '295b3732f27fb0b4fae3fe3a51c7ddc60752f7acabf74d5a5abb0998a8e506b1  frozen.json'){
                                throw 'Wrong component weighting study'
                            }
                            $parts=@(foreach($item in $component[3..5]){
                                if($item -eq 'waiting'){0;continue}
                                $value=ConvertFrom-MapPanelPayload $item
                                if($value.plan -ne $sizePlan -or $value.n -lt 0 -or $value.n -gt 7416){
                                    throw 'Invalid component validation progress'
                                }
                                $value.n
                            })
                            $d.calibration.component=@{parts=$parts;n=($parts|Measure-Object -Sum).Sum;total=22248}
                            $areaFile=Join-Path $PSScriptRoot '../docs/CHANGE_COMPONENT_AUDIT.json'
                            if($d.calibration.component.n -eq 22248 -and (Test-Path -LiteralPath $areaFile)){
                                $areaHash='a4dead935190a74e040563c5f42bf933973e93721c266881ac08270d5369c696'
                                $area=[IO.File]::ReadAllText($areaFile)|ConvertFrom-Json -AsHashtable
                                $evidence=@((& $Connect -Command 'cd work/runs/maps-v1/cd-component && sha256sum scores.json worker{0,1,2}.json') -split '\r?\n'|Where-Object {$_})
                                if((Get-FileHash -LiteralPath $areaFile).Hash -ne $areaHash -or
                                   $evidence.Count -ne 4 -or $evidence[0] -ne "$areaHash  scores.json" -or
                                   $component[2] -ne "$($area.binding)  frozen.json" -or $area.plan -ne $sizePlan -or
                                   $area.control -ne $unionHash -or $area.val -ne $votes.val -or $area.n -ne 22248 -or
                                   $area.rows.Count -ne 2 -or $area.shards.Count -ne 3){throw 'Unverified area report'}
                                foreach($i in 0..2){
                                    if($evidence[$i+1] -ne "$($area.shards[$i])  worker$i.json"){throw 'Changed area shard'}
                                }
                                foreach($mode in 'sqrt','equal'){
                                    if($area.rows[$mode].Count -ne 6){throw 'Incomplete area report'}
                                    foreach($arm in 'pixel','joint','union','rescue','union_agree','union_trim'){
                                        Test-ChangeComparison $area.rows[$mode][$arm] $votes.rows.fresh[$arm] $run.ref $d.joint.tiles $limits
                                    }
                                }
                                $d.calibration.component.audit=$area
                                $bandFile=Join-Path $PSScriptRoot '../docs/CHANGE_BAND_AUDIT.json'
                                if(Test-Path -LiteralPath $bandFile){
                                    $bandHash='e405241e15929f6ca26fe6a002ce938f4cb4fd1aa2cbd8a719d09f8a0d4b05fc'
                                    $bandPlan='2d292f32a9bc1f4ce4e13080785f594c7a7f326137e2f30fc2b0ae95ca6a9677'
                                    $bands=[IO.File]::ReadAllText($bandFile)|ConvertFrom-Json -AsHashtable
                                    $evidence=@((& $Connect -Command 'cd work/runs/maps-v1/cd-band && sha256sum plan.json scores.json') -split '\r?\n'|Where-Object {$_})
                                    if((Get-FileHash -LiteralPath $bandFile).Hash -ne $bandHash -or $evidence.Count -ne 2 -or
                                       $evidence[0] -ne "$bandPlan  plan.json" -or $evidence[1] -ne "$bandHash  scores.json" -or
                                       $bands.component -ne $areaHash -or $bands.plan -ne $bandPlan -or $bands.val -ne $area.val -or
                                       $bands.n -ne 22248 -or $bands.rows.Count -ne 3){throw 'Unverified area band report'}
                                    foreach($arm in 'raw_band','vote_band','tiny_raw'){
                                        $b=$bands.rows[$arm]
                                        Test-ChangeComparison $b $area.rows.equal.union_agree.change $run.ref $d.joint.tiles $limits
                                        if(($b.sources|Measure-Object -Sum).Sum -ne 22248 -or $b.vs_qwen.fp_delta.any_empty -ne 0 -or
                                           $b.vs_qwen.fp_delta.medium_empty -gt 0 -or $b.vs_qwen.fp_delta.large_empty -gt 0){
                                            throw 'Unexpected area band dispatch'
                                        }
                                    }
                                    $d.calibration.component.bands=$bands
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
$repair=(& $Connect -Command @'
cd work/runs/maps-v1/fusion-sam 2>/dev/null || exit 0
if test -s plan.json; then
    sha256sum plan.json
    for part in 0 1; do
        if test -s "part$part.status.json"; then base64 -w0 "part$part.status.json"; else printf '%s' "-$part"; fi
        printf '\n'
    done
    if test -s audit.json; then
        sha256sum index.json private-gallery.json
        base64 -w0 audit.json
        printf '\n'
    fi
fi
'@) -join "`n"
if($repair){
    $lines=@($repair -split '\r?\n' | Where-Object { $_ })
    $plan='6727a0ac3dde32bb897156b97c20d15be9d0cb09f7ce083afc6e86c877b20a32'
    if($lines[0] -ne "$plan  plan.json" -or $lines.Count -notin @(3,6)){throw 'Wrong SAM map comparison'}
    $n=0
    foreach($i in 0,1){
        if($lines[$i+1] -eq "-$i"){continue}
        $part=ConvertFrom-MapPanelPayload $lines[$i+1]
        if($part.plan -ne $plan -or $part.total -ne 250 -or $part.n -lt 1 -or $part.n -gt 250){
            throw 'Different SAM shard'
        }
        $n+=$part.n
    }
    $d.fusionSam=@{n=$n;total=500}
    if($lines.Count -eq 6){
        $a=ConvertFrom-MapPanelPayload $lines[5]
        if($n -ne 500 -or $a.plan -ne $plan -or $a.train -ne $d.train -or $a.val -ne $d.aligned.val -or
           $a.weights -ne $d.fusionAudit.weights -or $a.scores -ne $d.fusionAudit.scores -or
           $a.sam -ne '0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6' -or
           $a.n -ne 1000 -or $a.unique -ne 500 -or $a.groups -ne 79 -or $a.effects.Count -ne 3 -or
           $a.rows.Count -ne 3 -or $lines[3] -ne "$($a.index)  index.json" -or
           $lines[4] -ne "$($a.gallery)  private-gallery.json"){throw 'Incomplete SAM map audit'}
        $d.fusionSam.audit=$a
        $file=Join-Path $PSScriptRoot '../docs/FUSION_SAM_REVIEW.json'
        $auditFile=Join-Path $PSScriptRoot '../docs/FUSION_SAM_AUDIT.json'
        if((Test-Path -LiteralPath $file) -and (Test-Path -LiteralPath $auditFile)){
            $review=[IO.File]::ReadAllText($file)|ConvertFrom-Json -AsHashtable
            $hash=(Get-FileHash -LiteralPath $file).Hash.ToLower()
            $remote=@((& $Connect -Command 'cd work/runs/maps-v1 && sha256sum fusion-sam/audit.json fusion-sam-review.json') -split '\r?\n'|Where-Object { $_ })
            if($remote.Count -ne 2 -or $remote[0] -ne "$($review.audit)  fusion-sam/audit.json" -or
               $remote[1] -ne "$hash  fusion-sam-review.json" -or (Get-FileHash -LiteralPath $auditFile).Hash -ne $review.audit -or
               $review.plan -ne $plan -or $review.n -ne 1000 -or $review.unique -ne 500 -or $review.bounds.Count -ne 4 -or
               $review.dense_edits.expand.all -ne $a.edits.expand -or $review.dense_edits.mutual.all -ne $a.edits.mutual){
                throw 'Different spatial reach audit'
            }
            $d.fusionSam.review=$review
        }
        Import-VerifiedMapGallery 'fusion-sam' $a.gallery $a.scores @('expand','mutual')
    }
}
function Add-MapDecoderStudy([string]$Study,[string]$Key,[string]$Plan,[string]$Reference,
                              [string[]]$Arms,[int]$Steps) {
    if($Study -notin 'land-pyramid-v2','land-support-v2','land-sam-features-v4','land-points','land-registration','land-mixer','land-cross','land-group','land-context-v2','land-lines','land-contrast','land-hierarchy','land-presence','region-presence','land-paths','path-palette','path-reader','land-rivals','land-overlap','registered-reader','generated-reader','land-latent','land-code-loss','palette-guidance-v3','map-registration'){throw 'Invalid study directory'}
    $command=@'
cd work/runs/maps-v1/STUDY 2>/dev/null || exit 0
if test -s status.json; then
    sha256sum plan.json
    base64 -w0 status.json
    printf '\n'
    if test -s audit.json; then
        if test 'STUDY' = 'land-points' || test 'STUDY' = 'land-registration' || test 'STUDY' = 'land-mixer' || test 'STUDY' = 'land-cross' || test 'STUDY' = 'land-group' || test 'STUDY' = 'land-context-v2' || test 'STUDY' = 'land-lines' || test 'STUDY' = 'land-contrast' || test 'STUDY' = 'land-hierarchy' || test 'STUDY' = 'land-presence' || test 'STUDY' = 'region-presence' || test 'STUDY' = 'land-paths' || test 'STUDY' = 'path-reader' || test 'STUDY' = 'path-palette' || test 'STUDY' = 'land-rivals' || test 'STUDY' = 'land-overlap' || test 'STUDY' = 'registered-reader' || test 'STUDY' = 'generated-reader' || test 'STUDY' = 'land-latent' || test 'STUDY' = 'land-code-loss' || test 'STUDY' = 'palette-guidance-v3' || test 'STUDY' = 'map-registration'; then
            test -s verified.sha256 || exit 0
            sha256sum --check --status verified.sha256 || exit 1
        fi
        sha256sum scores.json predictions.json epoch.pt
        base64 -w0 scores.json
        printf '\n'
        base64 -w0 audit.json
        printf '\n'
        sha256sum private-gallery.json audit.json
    fi
fi
'@
    $lines=@((& $Connect -Command $command.Replace('STUDY',$Study)) -split '\r?\n'|Where-Object { $_ })
    if(!$lines.Count){return}
    $st=ConvertFrom-MapPanelPayload $lines[1]
    $sizes=@{train=$Steps;validation=500;complete=1000}
    if($Study -eq 'map-registration'){$sizes.encode=3177}
    if($lines[0] -ne "$Plan  plan.json" -or $st.plan -ne $Plan -or $st.train -ne $d.train -or $st.val -ne $d.aligned.val -or
       $st.total -ne $sizes[$st.stage] -or $st.n -le 0 -or $st.n -gt $st.total -or $lines.Count -notin @(2,9)){
        throw "Unexpected study $Study"
    }
    $d[$Key]=@{stage=$st.stage;n=$st.n;total=$st.total}
    if($lines.Count -eq 9){
        $sc=ConvertFrom-MapPanelPayload $lines[5]
        $a=ConvertFrom-MapPanelPayload $lines[6]
        $pairs=($Arms.Count+2)*($Arms.Count+1)/2
        $expectedRows=$Arms.Count+1
        if($Study -eq 'map-registration'){
            $archive=Join-Path $PSScriptRoot '../docs/MAP_REGISTRATION_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $pairs=10
            $expectedRows=5
            $proof=@((& $Connect -Command 'cd work/runs/maps-v1/map-registration && test "$(wc -l < verified.sha256)" -eq 8 && sha256sum rgb-index.json targets/index.json') -split '\r?\n'|Where-Object {$_})
            if($proof.Count -ne 2 -or $proof[0] -ne "$($a.colors)  rgb-index.json" -or
               $proof[1] -ne "$($a.cache.aligned)  targets/index.json" -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               $a.offsets -ne 'a4edf1e0c45ea15f09543e90ac774df90e4a0a9f8a2563859546799f83623cc6' -or
               $a.cache.labels.index -ne $binding.index -or $a.cache.sam.index -ne $d.samLand.index -or
               $a.cache.labels.n -ne 9100 -or $a.cache.sam.n -ne 9100 -or $a.edits.Count -ne 3 -or
               !$a.effects['map_center − map_area'] -or !$a.effects['map_fine − map_center'] -or
               !$d.paletteGuide.audit){throw 'Incorrect registered label experiment'}
            $r=$d.paletteGuide.audit
            foreach($k in 'to_center','center_sharp'){
                foreach($i in 0,1){
                    if($a.rows[$k].seven[$i] -ne $r.rows[$k].seven[$i]){throw 'Different generated control'}
                }
            }
            foreach($k in $Arms){
                $e=$a.edits[$k]
                $ref=$r.edits.center_sharp
                if(!$a.effects["$k − center_sharp"] -or $e.valid -ne $ref.valid -or $e.band -ne $ref.band -or
                   $e.band_before -ne $ref.band_wrong -or $e.band_roads -ne 1205076 -or
                   $e.wrong -ne $ref.wrong+$e.damaged-$e.corrected){throw 'Different registered map counts'}
            }
        }
        if($Study -eq 'palette-guidance-v3'){
            $archive=Join-Path $PSScriptRoot '../docs/PALETTE_GUIDANCE_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $pairs=10
            $expectedRows=5
            $colorIndex=(& $Connect -Command 'cd work/runs/maps-v1/palette-guidance-v3 && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum rgb-index.json') -join ''
            if($colorIndex.Trim() -ne "$($a.colors)  rgb-index.json" -or $lines[7] -ne "$($a.gallery)  private-gallery.json" -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or $a.plan -ne $Plan -or
               $a.registration -ne '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' -or
               $a.cache.labels.index -ne $binding.index -or $a.cache.sam.index -ne $d.samLand.index -or
               $a.cache.labels.n -ne 9100 -or $a.cache.sam.n -ne 9100 -or $a.edits.Count -ne 3){
                throw 'Unverified palette guidance'
            }
            $comparison=$d.codeLoss.audit
            foreach($i in 0,1){
                if($a.rows.code_boundary.seven[$i] -ne $comparison.rows.code_boundary.seven[$i] -or
                   $a.rows.to_center.seven[$i] -ne $d.registration.audit.rows.to_center.seven[$i]){
                    throw 'Different palette comparison'
                }
            }
            foreach($name in $Arms){
                $e=$a.edits[$name]
                if(!$a.effects["$name − code_boundary"] -or $e.valid -ne $comparison.edits.code_boundary.valid -or
                   $e.band_before -ne $comparison.edits.code_boundary.band_wrong -or
                   $e.wrong -ne $comparison.edits.code_boundary.wrong+$e.damaged-$e.corrected){
                    throw 'Inconsistent palette pixel counts'
                }
            }
        }
        if($Study -eq 'path-reader'){
            $archive=Join-Path $PSScriptRoot '../docs/PATH_READER_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $pairs=10
            $expectedRows=5
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/path-reader && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            $r=$d.pathPalette.audit
            if(!$r -or $proof -ne '6ff451b04ee85d1f3faf915e8c94db7bdd5c26509bbe258252e25e50264ef34e  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               $a.cache.aligned -ne $r.cache.aligned -or $a.cache.labels.index -ne $binding.index -or
               $a.cache.sam.index -ne $d.samLand.index -or $a.edits.Count -ne 3 -or
               !$a.effects['map_skip − prior_skip'] -or !$a.effects['map_only − map_skip']){
                throw 'Wrong inputs for generated code comparison'
            }
            foreach($k in 'path_hard','path_square'){
                foreach($name in $r.rows[$k].counts.Keys){
                    foreach($item in $r.rows[$k].counts[$name].Keys){
                        if($a.rows[$k].counts[$name][$item] -ne $r.rows[$k].counts[$name][$item]){
                            throw 'Different map reader control'
                        }
                    }
                }
            }
            foreach($k in $Arms){
                $v=$a.edits[$k]
                $net=0
                foreach($i in 0..10){$net+=$a.rows[$k].matrix[$i][$i]-$r.rows.path_square.matrix[$i][$i]}
                if($v.valid -ne $r.edits.path_hard.valid -or $v.band -ne $r.edits.path_hard.band -or
                   $v.wrong -ne $r.edits.path_hard.wrong+$v.map_damaged-$v.map_corrected -or
                   $v.classifier_corrected-$v.classifier_damaged -ne $net){
                    throw 'Inconsistent reader corrections'
                }
            }
        }
        if($Study -eq 'registered-reader'){
            $archive=Join-Path $PSScriptRoot '../docs/REGISTERED_READER_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $pairs=21
            $expectedRows=7
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/registered-reader && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            $r=$d.mapRegistration.audit
            if(!$r -or $proof -ne '6a44cc9c65a95f4d3160c1759b993ccc2a6178ae011e74604aa2ac0cf2b14c08  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               $a.cache.aligned -ne $r.cache.aligned -or $a.cache.labels.index -ne $binding.index -or
               $a.cache.sam.index -ne $d.samLand.index -or $a.cache.labels.n -ne 9100 -or
               $a.cache.sam.n -ne 9100 -or $a.edits.Count -ne 4 -or $a.sources.Count -ne 4 -or
               !$a.effects['decode_center − decode_area'] -or !$a.effects['decode_fine − decode_center'] -or
               !$a.effects['decode_paired − decode_center']){throw 'Invalid registered map readers'}
            $source=@{decode_area='map_area';decode_center='map_center';decode_fine='map_fine';decode_paired='map_center'}
            foreach($k in $Arms){
                $src=$source[$k]
                $e=$a.edits[$k]
                $correct=0
                foreach($i in 0..10){$correct+=$a.rows[$k].matrix[$i][$i]}
                if($a.sources[$k] -ne $src -or !$a.effects["$k − $src"] -or
                   $e.changed -lt $e.corrected+$e.damaged -or $e.near_correct -gt $e.corrected -or
                   $e.near_damage -gt $e.damaged -or $e.edge_correct -gt $e.corrected -or $e.edge_damage -gt $e.damaged -or
                   $r.edits[$src].valid-$correct -ne $r.edits[$src].wrong+$e.damaged-$e.corrected -or
                   $e.edge_wrong -ne $r.edits[$src].band_wrong+$e.edge_damage-$e.edge_correct){
                    throw 'Changed registered map edit counts'
                }
                foreach($i in 1..10){
                    $label=$a.labels[$i]
                    $count=$r.rows[$src].counts[$label]
                    foreach($f in $count.Keys){
                        if($a.rows[$src].counts[$label][$f] -ne $count[$f]){throw 'Different registered map baseline'}
                    }
                }
            }
        }
        if($Study -eq 'generated-reader'){
            $archive=Join-Path $PSScriptRoot '../docs/GENERATED_READER_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $pairs=10
            $expectedRows=5
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/generated-reader && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            if($proof -ne '1d14bdbf7af4d395234f60b4ad64c83a24d30103117751ff90e6bc7ace2e155c  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               $a.cache.labels.index -ne $binding.index -or $a.cache.sam.index -ne $d.samLand.index -or
               $a.cache.labels.n -ne 9100 -or $a.cache.sam.n -ne 9100 -or $a.edits.Count -ne 3 -or
               !$a.effects['read_generated − read_label'] -or !$a.effects['read_neighbors − read_generated'] -or
               !$d.paletteGuide.audit){throw 'Incorrect class reader study'}
            $r=$d.paletteGuide.audit
            foreach($k in 'to_center','center_sharp'){
                foreach($i in 0,1){
                    if($a.rows[$k].seven[$i] -ne $r.rows[$k].seven[$i]){throw 'Different generated control'}
                }
            }
            foreach($k in $Arms){
                $e=$a.edits[$k]
                $correct=0
                foreach($i in 0..10){$correct+=$a.rows[$k].matrix[$i][$i]}
                if(!$a.effects["$k − center_sharp"] -or $e.changed -lt $e.damaged+$e.corrected -or
                   $e.near_correct -gt $e.corrected -or $e.near_damage -gt $e.damaged -or
                   $r.edits.center_sharp.valid-$correct -ne $r.edits.center_sharp.wrong+$e.damaged-$e.corrected){
                    throw 'Different readout errors'
                }
            }
        }
        if($Study -eq 'path-palette'){
            $archive=Join-Path $PSScriptRoot '../docs/PATH_PALETTE_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $pairs=10
            $expectedRows=4
            $proof=@((& $Connect -Command 'cd work/runs/maps-v1/path-palette && test "$(wc -l < verified.sha256)" -eq 8 && sha256sum smoke.json rgb-index.json') -split '\r?\n'|Where-Object {$_})
            $control=$d.mapRegistration.audit
            if($proof.Count -ne 2 -or $proof[0] -ne 'c8d27a89727444b5db1d2855e81a67f41ff78e53320f6ba55d7c947179dfa158  smoke.json' -or
               $proof[1] -ne "$($a.colors)  rgb-index.json" -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               !$d.landPaths.audit -or !$control -or $a.offsets -ne $control.offsets -or
               $a.guide -ne '358c44fc6a118f5226f40ee71ac4282ae9ee9f1eb93db8a151d4a174c1a80b67' -or
               $a.cache.aligned -ne $control.cache.aligned -or $a.cache.sam.index -ne $d.samLand.index -or
               $a.cache.labels.index -ne $control.cache.labels.index -or $a.edits.Count -ne 2 -or $a.bins.Count -ne 2 -or
               !$a.effects['path_hard − path_soft'] -or !$a.effects['path_soft − map_center'] -or
               !$a.effects['path_soft − path_square'] -or !$a.effects['path_hard − path_square']){
                throw 'Unverified guide or map generator'
            }
            foreach($k in 'map_center','path_square'){
                $v=if($k -eq 'map_center'){$control.rows[$k]}else{$d.landPaths.audit.rows[$k]}
                foreach($name in $v.counts.Keys){
                    foreach($item in $v.counts[$name].Keys){
                        if($a.rows[$k].counts[$name][$item] -ne $v.counts[$name][$item]){throw 'Changed map baseline'}
                    }
                }
            }
            $base=$control.edits.map_center
            foreach($k in $Arms){
                $v=$a.edits[$k]
                $b=$a.bins[$k]
                if($v.valid -ne $base.valid -or $v.band -ne $base.band -or $v.band_before -ne $base.band_wrong -or
                   $v.wrong -ne $base.wrong+$v.damaged-$v.corrected -or $v.wrong -ne $b.near_wrong+$b.far_wrong -or
                   $b.far_wrong -gt $v.valid-$v.near -or $b.near_wrong -gt $v.near -or $b.band_far_wrong -gt $b.band_far){
                    throw 'Inconsistent palette error counts'
                }
            }
        }
        if($Study -eq 'land-rivals'){
            $archive=Join-Path $PSScriptRoot '../docs/LAND_RIVALS_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/land-rivals && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            if($proof -ne 'f6f07120e85c916a94767b7b4da49d5475057584b3369eb9fe1d29ee80681148  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               $a.index -ne 'a4edf1e0c45ea15f09543e90ac774df90e4a0a9f8a2563859546799f83623cc6' -or
               !$d.landHierarchy.audit -or $a.cache.index -ne $d.samLand.index -or
               $a.cache.plan -ne $samCache -or $a.cache.n -ne 9100 -or
               !$a.effects['rival_tile − rival_pixel'] -or !$a.effects['rival_pixel − hier_resume'] -or
               !$a.effects['rival_tile − hier_resume']){throw 'Unverified rival supervision'}
            foreach($i in 1..10){
                $label=$a.labels[$i]
                $stored=$d.landHierarchy.audit.rows.hier_resume.counts[$label]
                foreach($field in $stored.Keys){
                    if($a.rows.hier_resume.counts[$label][$field] -ne $stored[$field]){throw 'Changed classifier control'}
                }
                foreach($k in $Arms){
                    $v=$a.rows[$k].counts[$label]
                    if($v.n -ne 100 -or $v.empty -ne 20 -or $v.tp+$v.fn -ne $stored.tp+$stored.fn){
                        throw 'Different rival support'
                    }
                }
            }
        }
        if($Study -eq 'land-paths'){
            $archive=Join-Path $PSScriptRoot '../docs/LAND_PATHS_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/land-paths && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            if($proof -ne '01010819a132d7b51aca1425a870454cfd6912e4911b703967981fb637d47f8c  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               $a.index -ne 'a4edf1e0c45ea15f09543e90ac774df90e4a0a9f8a2563859546799f83623cc6' -or
               !$d.registration.audit -or $a.cache.index -ne $d.samLand.index -or
               $a.cache.plan -ne $samCache -or $a.cache.n -ne 9100 -or
               !$a.effects['path_square − path_cross'] -or !$a.effects['path_square − to_center'] -or
               !$a.effects['path_cross − to_center']){throw 'Unverified feature paths'}
            foreach($i in 1..10){
                $label=$a.labels[$i]
                $stored=$d.registration.audit.rows.to_center.counts[$label]
                foreach($field in $stored.Keys){
                    if($a.rows.to_center.counts[$label][$field] -ne $stored[$field]){throw 'Changed classifier control'}
                }
                foreach($k in $Arms){
                    $v=$a.rows[$k].counts[$label]
                    if($v.n -ne 100 -or $v.empty -ne 20 -or $v.tp+$v.fn -ne $stored.tp+$stored.fn){
                        throw 'Different feature path support'
                    }
                }
            }
        }
        if($Study -eq 'land-overlap'){
            $archive=Join-Path $PSScriptRoot '../docs/LAND_OVERLAP_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/land-overlap && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            $refFile=Join-Path $PSScriptRoot '../docs/LAND_ERROR_DISTANCE_AUDIT.json'
            if($proof -ne 'be55b1042c040692d3dfdb08e9a351fd6ad82e97951818b50d9d27c65159039f  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               !$d.landContrast.audit -or $a.training_pixels.Count -ne 3 -or
               $a.diagnostic -ne '817c4a7d60666cbd9715fe47d3ff098f0131ec3de6eaf8718f519b9550c6807a' -or
               $a.diagnostic -ne (Get-FileHash -LiteralPath $refFile).Hash -or
               ($a.bins -join ',') -ne '1-2,3-8,>8,absent' -or $a.errors.Count -ne 3 -or
               !$a.effects['iou_far − iou_flat'] -or !$a.effects['iou_flat − line_pair'] -or
               !$a.effects['iou_far − line_pair']){throw 'Unverified overlap study'}
            $data=([IO.File]::ReadAllText($refFile)|ConvertFrom-Json -AsHashtable).rows.line_pair.classes
            $total=$a.training_pixels[0][0]+$a.training_pixels[1][0]
            foreach($i in 0..6){
                if($a.training_pixels[0][$i] -le 0 -or $a.training_pixels[2][$i] -le 0 -or
                   $a.training_pixels[2][$i] -ge $a.training_pixels[1][$i] -or
                   $a.training_pixels[0][$i]+$a.training_pixels[1][$i] -ne $total -or
                   $total -gt 2385510400L){throw 'Wrong native overlap pixel support'}
            }
            foreach($k in @('line_pair')+$Arms){
                if($a.errors[$k].Count -ne 10){throw 'Missing error classes'}
                foreach($i in 1..10){
                    $name=$a.labels[$i]
                    $m=$a.errors[$k][$name]
                    $v=$a.rows[$k].counts[$name]
                    if($v.n -ne 100 -or $v.empty -ne 20 -or $m.fp[3] -ne $v.empty_fp -or
                       $m.fp.Count -ne 4 -or $m.fn.Count -ne 4 -or ($m.fp|Measure-Object -Sum).Sum -ne $v.fp -or
                       ($m.fn|Measure-Object -Sum).Sum -ne $v.fn){throw 'Wrong overlap error totals'}
                    if($k -eq 'line_pair' -and (($m.fp -join ',') -ne ($data[$name].fp -join ',') -or
                       ($m.fn -join ',') -ne ($data[$name].fn -join ',') -or $v.tp -ne $data[$name].tp)){
                        throw 'Changed line distance baseline'
                    }
                }
            }
        }
        if($Study -eq 'region-presence'){
            $archive=Join-Path $PSScriptRoot '../docs/REGION_PRESENCE_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/region-presence && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            if($proof -ne 'fc776b9b41cff2f1717a5a932e82ab96d399c728f407854c10ffb0f074c8e6d0  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               !$d.landPresence.audit -or !$d.landContrast.audit -or $a.counts.Count -ne 10 -or
               $a.presence -ne '675129101a65b163624e1fadd5aa2b01fdbac69baae0a6d6be3ce8e38aa2ffef' -or
               $a.omissions.Count -ne 4 -or $a.regions -ne 145600 -or
               ($a.counts -join ',') -ne '66084,81896,27081,87662,31134,49776,5287,19730,22814,17632' -or
               $a.weights -ne '4bd1fb895a76493df18020890ad65355e596001bd94339da3f8108c4e40ce79b' -or
               !$a.effects['support_local − support_tile'] -or !$a.effects['support_mean − support_local']){
                throw 'Unverified regional presence study'
            }
            foreach($k in (@('line_pair')+$Arms)){
                if($a.omissions[$k].Count -ne 10 -or ($k -ne 'line_pair' -and !$a.effects["$k − line_pair"])){
                    throw 'Missing regional comparison'
                }
                foreach($i in 1..10){
                    $name=$a.labels[$i]
                    $m=$a.omissions[$k][$name]
                    $v=$a.rows[$k].counts[$name]
                    if(!$m -or $a.counts[$i-1] -le 0 -or $a.counts[$i-1] -ge $a.regions -or
                       $v.n -ne 100 -or $v.empty -ne 20 -or $m.fp -ne $v.empty_fp -or
                       $m.blank -gt 20 -or $m.missed -gt 80 -or $m.pixels -gt $v.fn){
                        throw 'Wrong regional totals'
                    }
                    if($k -eq 'line_pair'){
                        foreach($field in $v.Keys){
                            if($v[$field] -ne $d.landContrast.audit.rows.line_pair.counts[$name][$field]){
                                throw 'Changed native-resolution control'
                            }
                        }
                    }
                }
            }
        }
        if($Study -eq 'land-presence'){
            $archive=Join-Path $PSScriptRoot '../docs/LAND_PRESENCE_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/land-presence && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            if($proof -ne 'be5cdaf67c78726ae54b439421606b91ebe97c634d1c91f0463801ab68cdfee8  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               !$d.registration.audit -or $a.counts.Count -ne 10 -or $a.omissions.Count -ne 4 -or
               ($a.counts -join ',') -ne '5590,6799,4624,7830,5164,6593,1609,2841,3308,3985' -or
               $a.rows.to_center.seven[0] -ne $d.registration.audit.rows.to_center.seven[0] -or
               $a.rows.to_center.seven[1] -ne $d.registration.audit.rows.to_center.seven[1]){
                throw 'Unverified class presence study'
            }
            foreach($k in (@('to_center')+$Arms)){
                if($a.omissions[$k].Count -ne 10 -or ($k -ne 'to_center' -and !$a.effects["$k − to_center"])){
                    throw 'Missing presence comparison'
                }
                foreach($i in 1..10){
                    $name=$a.labels[$i]
                    $m=$a.omissions[$k][$name]
                    $v=$a.rows[$k].counts[$name]
                    if(!$m -or $a.counts[$i-1] -le 0 -or $a.counts[$i-1] -ge 9100 -or
                       $v.n -ne 100 -or $v.empty -ne 20 -or $m.fp -ne $v.empty_fp -or
                       $m.blank -gt 20 -or $m.missed -gt 80 -or $m.pixels -gt $v.fn){
                        throw 'Wrong whole-tile error counts'
                    }
                }
            }
        }
        if($Study -eq 'land-hierarchy'){
            $archive=Join-Path $PSScriptRoot '../docs/LAND_HIERARCHY_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/land-hierarchy && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            if($proof -ne '9037353d3c6da60f046ae9cd797e247f034548826b36d2ba94564e9dfd83bf31  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               !$d.registration.audit -or !$d.landChildren -or $a.children -ne $childDigest -or
               $a.offsets -ne $offsetAudit -or !$a.effects['hier_fine − hier_broad'] -or
               !$a.effects['hier_broad − hier_resume'] -or !$a.effects['hier_resume − to_center'] -or
               $a.rows.to_center.seven[0] -ne $d.registration.audit.rows.to_center.seven[0] -or
               $a.rows.to_center.seven[1] -ne $d.registration.audit.rows.to_center.seven[1]){
                throw 'Unverified hierarchical supervision'
            }
        }
        if($Study -eq 'land-contrast'){
            $archive=Join-Path $PSScriptRoot '../docs/LAND_CONTRAST_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            $pairs=10
            $expectedRows=4
            $proof=(& $Connect -Command 'cd work/runs/maps-v1/land-contrast && test "$(wc -l < verified.sha256)" -eq 7 && sha256sum smoke.json') -join ''
            if($proof -ne '7468e4d699449b055f6adde83007e861ec7c678757f98860d8c0bbce8d8c42fa  smoke.json' -or
               $lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               !$d.landLines.audit -or !$a.effects['line_pair − line_native'] -or
               !$a.effects['line_mass − line_native'] -or $a.training_mass.Count -ne 2 -or
               $a.training_mass[0].Count -ne 11 -or $a.training_mass[1].Count -ne 11 -or
               $a.zones.Count -ne 4){throw 'Unverified narrow edge experiment'}
            foreach($k in @('line_native','line_thin')+$Arms){
                $v=$a.zones[$k]
                foreach($i in 0..10){
                    foreach($j in 0..10){
                        if($v.band[$i][$j]+$v.interior[$i][$j]+$v.incomplete[$i][$j] -ne $a.rows[$k].matrix[$i][$j] -or
                           ($k -notin $Arms -and $a.rows[$k].matrix[$i][$j] -ne $d.landLines.audit.rows[$k].matrix[$i][$j])){
                            throw 'Changed line contrast baseline or grid'
                        }
                    }
                }
            }
        }
        if($Study -eq 'land-lines'){
            $archive=Join-Path $PSScriptRoot '../docs/LAND_LINES_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            if($lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               $a.source -ne 'a5e38fa4a3202d14bef7c6b588a8301fe51b79007f0331efd76046efd8712b09' -or
               !$d.registration.audit -or $a.offsets -ne $offsetAudit -or
               $a.zone_source -ne '50d3c5065a06ebc97bce9421d479c4a142568e3650e7d976b9677feef6a3acd7' -or
               !$a.effects['line_native − line_average'] -or !$a.effects['line_thin − line_native'] -or
               !$a.effects['line_thin − to_center'] -or $a.zones.Count -ne 4 -or
               $a.rows.to_center.seven[0] -ne $d.registration.audit.rows.to_center.seven[0] -or
               $a.rows.to_center.seven[1] -ne $d.registration.audit.rows.to_center.seven[1]){
                throw 'Unverified line decoder results'
            }
            foreach($k in @('to_center')+$Arms){
                $v=$a.zones[$k]
                foreach($i in 0..10){
                    foreach($j in 0..10){
                        if($v.band[$i][$j]+$v.interior[$i][$j]+$v.incomplete[$i][$j] -ne
                           $a.rows[$k].matrix[$i][$j]){throw 'Invalid line decoder confusion totals'}
                    }
                }
            }
        }
        if($Study -eq 'land-context-v2'){
            $archive=Join-Path $PSScriptRoot '../docs/LAND_CONTEXT_AUDIT.json'
            if(!(Test-Path -LiteralPath $archive)){return}
            if($lines[8] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or
               $lines[7] -ne "$($a.gallery)  private-gallery.json" -or $a.plan -ne $Plan -or
               $a.source -ne 'a5e38fa4a3202d14bef7c6b588a8301fe51b79007f0331efd76046efd8712b09' -or
               !$d.registration.audit -or $a.offsets -ne $offsetAudit -or
               !$a.effects['region_area − region_pool'] -or !$a.effects['region_pool − cell_only'] -or
               !$a.effects['region_area − to_center'] -or
               $a.rows.to_center.seven[0] -ne $d.registration.audit.rows.to_center.seven[0] -or
               $a.rows.to_center.seven[1] -ne $d.registration.audit.rows.to_center.seven[1]){
                throw 'Unverified regional decoder results'
            }
        }
        if($Study -eq 'land-cross'){$pairs=21;$expectedRows=6}
        if($Study -eq 'land-latent'){$pairs=7}
        if($Study -eq 'land-code-loss'){$pairs=13;$expectedRows=$Arms.Count+2}
        if($st.stage -ne 'complete' -or $st.n -ne 1000 -or $st.scores -ne $a.scores -or $sc.plan -ne $Plan -or
           $lines[2] -ne "$($a.scores)  scores.json" -or $lines[3] -ne "$($sc.index)  predictions.json" -or
           $lines[4] -ne "$($a.weights)  epoch.pt" -or $a.weights -ne $sc.weights -or $a.val -ne $st.val -or
           $a.reference -ne $Reference -or $a.train -ne $d.train -or $a.n -ne 1000 -or $a.unique -ne 500 -or
           $a.groups -ne 79 -or $a.effects.Count -ne $pairs -or $a.rows.Count -ne $expectedRows -or
           $sc.rows.Count -ne $Arms.Count -or $lines[8] -cnotmatch '^([0-9a-f]{64})  audit\.json$'){
            throw "Unverified results $Study"
        }
        $digest=$Matches[1]
        if(($Key -eq 'pyramid' -and $digest -ne $pyramidAudit) -or
           ($Key -eq 'points' -and ($digest -ne '976cf50986ee13f0596bbba7eb42923e09b6e0e68a1dab711a5d91e67f481d89' -or
              (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LAND_POINTS_AUDIT.json')).Hash -ne $digest)) -or
           ($Key -eq 'codeLoss' -and (!$d.latentDecoded.audit -or !$a.rows.semantic -or !$a.rows.generated -or
              $digest -ne 'bf75b1d9072157df5028d2b82008309b6c3621cec7b8a2a26089696766ce723b' -or
              (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LAND_CODE_LOSS_AUDIT.json')).Hash -ne $digest -or
              $a.plan -ne $Plan -or $a.cache.index -ne $binding.index -or $a.cache.n -ne 9100 -or
              $a.cache.plan -ne $targetPlan -or $a.edits.Count -ne 4 -or
              $lines[7] -ne "$($a.gallery)  private-gallery.json")) -or
           ($Key -eq 'latentDecoded' -and (!$d.support.audit -or !$a.rows.both -or $a.plan -ne $Plan -or
              $digest -ne $latentDigest -or $digest -ne '3acf887c6ba2749f0d01432b7d54f97f34404c50b61b9e84ffa260f0b22a62c9' -or
              (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LAND_LATENT_AUDIT.json')).Hash -ne $digest -or
              $a.cache.index -ne $binding.index -or $a.cache.n -ne 9100 -or
              $a.cache.plan -ne $targetPlan -or $a.edits.Count -ne 3 -or
              $lines[7] -ne "$($a.gallery)  private-gallery.json")) -or
           ($Key -eq 'support' -and (!$d.pyramid.audit -or !$a.rows.edge -or $digest -ne $supportAudit)) -or
           ($Key -eq 'registration' -and ($a.offsets -ne $offsetAudit -or
              $digest -ne '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' -or
              (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LAND_REGISTRATION_AUDIT.json')).Hash -ne $digest)) -or
           ($Key -in 'mixer','cross','groupOffsets','landContext','landLines','landContrast','landHierarchy','landPresence','regionPresence','landOverlap' -and ($a.cache.index -ne $d.samLand.index -or $a.cache.plan -ne $samCache -or $a.cache.n -ne 9100)) -or
           ($Key -eq 'mixer' -and ($digest -ne 'ef8fd0cc1b458fa7673aeafa32b958d9422af70df8c629665049f44e8989d965' -or
              (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LAND_MIXER_AUDIT.json')).Hash -ne $digest)) -or
           ($Key -eq 'groupOffsets' -and (!$d.registration.audit -or $a.offsets -ne $offsetAudit -or
            $digest -ne 'ca7d5d28c824e224711b4a97b322ef86a0108aa85f086ee8b06b9ff17b9859d2' -or
            (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LAND_GROUP_AUDIT.json')).Hash -ne $digest -or
            !$a.effects['peer_all − own_only'] -or !$a.effects['peer_tight − own_only'] -or
            $a.peers -ne $peerDigest -or $a.plan -ne $Plan -or !$a.rows.to_center -or
            $a.rows.to_center.seven[0] -ne $d.registration.audit.rows.to_center.seven[0] -or
            $a.rows.to_center.seven[1] -ne $d.registration.audit.rows.to_center.seven[1] -or
            $lines[7] -ne "$($a.gallery)  private-gallery.json")) -or
         ($Key -eq 'cross' -and (!$d.mixer.audit -or !$d.registration.audit -or $a.offsets -ne $offsetAudit -or
            $digest -ne 'fbbffc40ee1a95d475232750bfd5ce32df1db6c9f904d9b3b771385346adfbca' -or
            (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LAND_CROSS_AUDIT.json')).Hash -ne $digest -or
            !$a.effects['raw_local − center_local'] -or !$a.effects['center_local − same_area'] -or
              !$a.rows.same_area -or !$a.rows.to_center -or $a.plan -ne $Plan -or
              $a.mixer -ne 'ef8fd0cc1b458fa7673aeafa32b958d9422af70df8c629665049f44e8989d965' -or
              $lines[7] -ne "$($a.gallery)  private-gallery.json")) -or
           ($Key -in 'points','registration','mixer' -and (!$d.samFeatures.audit -or !$a.rows.dual -or $a.plan -ne $Plan -or
              $lines[7] -ne "$($a.gallery)  private-gallery.json")) -or
           ($Key -eq 'samFeatures' -and (!$d.support.audit -or !$a.rows.both -or !$d.samLand.ready -or
              $digest -ne $denseAudit -or $a.plan -ne $Plan -or
              (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LAND_SAM_FEATURES_AUDIT.json')).Hash -ne $denseAudit -or
              $a.cache.index -ne $d.samLand.index -or $a.cache.plan -ne $samCache -or $a.cache.n -ne 9100 -or
              $lines[7] -ne "$($a.gallery)  private-gallery.json"))){
            throw "Unexpected reference $Study"
        }
        foreach($arm in $Arms){
            if(!$sc.rows[$arm] -or !$a.rows[$arm] -or $a.rows[$arm].counts.Count -ne 10){
                throw "Missing decoder $arm"
            }
        }
        if($Key -eq 'codeLoss'){
            $colors=(& $Connect -Command 'cd work/runs/maps-v1/land-code-loss && sha256sum rgb-index.json') -join ''
            if($colors.Trim() -ne "$($a.colors)  rgb-index.json"){throw 'Different code loss RGB index'}
            foreach($arm in 'generated','semantic'){
                foreach($i in 0,1){
                    if($a.rows[$arm].seven[$i] -ne $d.latentDecoded.audit.rows[$arm].seven[$i]){
                        throw 'Changed generation reference'
                    }
                }
            }
            foreach($arm in $Arms){
                $v=$a.edits[$arm]
                if($v.valid -ne $d.latentDecoded.audit.edits.generated.valid -or $v.band -le 0 -or
                   $v.wrong -ne $d.latentDecoded.audit.edits.generated.wrong+$v.damaged-$v.corrected){
                    throw 'Wrong generation edit counts'
                }
            }
        }
        $d[$Key].audit=$a
        if($lines[7] -cnotmatch '^([0-9a-f]{64})  private-gallery\.json$'){throw 'Missing decoder gallery'}
        Import-VerifiedMapGallery $Study $Matches[1] $a.scores $Arms
    }
}
$pyramidAudit='9c4e62f6d124999267b3eeccfc1f20a719bc7f319da3aee7645d184ceca8a667'
Add-MapDecoderStudy 'land-pyramid-v2' 'pyramid' '5dae719d55aa6d2269f4049564cd26e0dd62f3d9e053a2770bc13b3bc5f37928' `
    'cdd489fecf2799a25599d9de4bab012345d8ced4a0acfdbf83425a5e2cb22493' @('fine','edge','focal') 9104
$supportAudit='5aa8a96f59c443af23a05729a447fb0ad0cf9794a580d50cdd565375eb963ab9'
Add-MapDecoderStudy 'land-support-v2' 'support' '5a5779922e14d0b7a3890cd0a1b151ac26a3e4ffe31001856de93b3676cff01c' `
    $pyramidAudit @('resume','absent','sparse','both') 4552
$samCache='8f48f7c2797e0772d0cb8e55eab57e10c5c821b3860277aa535daa634634a27f'
$cmdSam=@'
cd work/runs/maps-v1/sam-land-cache 2>/dev/null || exit 0
for i in 0 1 2; do test -s progress$i.json || exit 0; done
sha256sum plan.json
for i in 0 1 2; do base64 -w0 progress$i.json; printf '\n'; done
if test -s checked.json; then
    sha256sum index.json
    base64 -w0 checked.json
    printf '\n'
fi
'@
$samLines=@((& $Connect -Command $cmdSam) -split '\r?\n'|Where-Object { $_ })
if($samLines.Count){
    if($samLines[0] -ne "$samCache  plan.json" -or $samLines.Count -notin 4,6){throw 'Unexpected SAM training cache'}
    $count=0
    foreach($i in 0..2){
        $v=ConvertFrom-MapPanelPayload $samLines[$i+1]
        if($v.plan -ne $samCache -or $v.total -ne @(3034,3033,3033)[$i] -or $v.n -lt 0 -or $v.n -gt $v.total){
            throw 'Different SAM training shards'
        }
        $count+=$v.n
    }
    $d.samLand=@{n=$count;total=9100;ready=$false}
    if($samLines.Count -eq 6){
        $stamp=ConvertFrom-MapPanelPayload $samLines[5]
        if($stamp.plan -ne $samCache -or $stamp.n -ne 9100 -or $samLines[4] -ne "$($stamp.index)  index.json"){
            throw 'Wrong SAM training index'
        }
        $d.samLand=@{n=$stamp.n;total=9100;ready=$true;index=$stamp.index}
    }
}
$denseAudit='48eae494246d34c8f4fcf8570b223a454ec5b3cfe82cbb5a775aae0f0531dda4'
Add-MapDecoderStudy 'land-sam-features-v4' 'samFeatures' 'b6fcfd01464896009f8cd4914cb87f10c8d91814df29eb10edc22adb74fea767' `
    $supportAudit @('detector','interactive','dual') 4552
Add-MapDecoderStudy 'land-points' 'points' '8f1aec640206f21fc85114336586cd438ebc1897e7970607076c3088975c7a1e' `
    $denseAudit @('context_only','native_rgb','uncertain_rgb') 4552
$offsetAudit='7348d88354e2916e3336fff09b06f351901f3b05d119fe249b87696db58e3d4d'
$offsetImages='f18d0d89c3fa0a33cac53fc68ed98cdf5407530226a10637dee135668aa7591e'
$offsetPath=Join-Path $PSScriptRoot '../docs/LAND_OFFSETS_AUDIT.json'
if((Get-FileHash -LiteralPath $offsetPath).Hash -ne $offsetAudit){throw 'Changed training offset statistics'}
$offsetSummary=[IO.File]::ReadAllText($offsetPath)|ConvertFrom-Json -AsHashtable
if($offsetSummary.train -ne $d.train -or $offsetSummary.n -ne 9100 -or $offsetSummary.groups -ne 414 -or
   $offsetSummary.accepted.n -ne 3177){throw 'Unmatched training offset cohort'}
$offsetDest=Join-Path $Dir 'private-land-offsets.json'
if(!(Test-Path -LiteralPath $offsetDest) -or (Get-FileHash -LiteralPath $offsetDest).Hash -ne $offsetImages){
    $tmp="$offsetDest.$PID.tmp"
    try {
        & $Connect -Download 'work/runs/maps-v1/land-offsets/private-gallery.json' -Destination $tmp
        if((Get-FileHash -LiteralPath $tmp).Hash -ne $offsetImages){throw 'Changed training examples'}
        [IO.File]::Move($tmp,$offsetDest,$true)
    } finally {
        if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
    }
}
$offsetPack=[IO.File]::ReadAllText($offsetDest)|ConvertFrom-Json -AsHashtable
if($offsetPack.audit -ne $offsetAudit -or $offsetPack['items'].Count -ne 8){throw 'Wrong offset gallery'}
foreach($item in $offsetPack['items']){
    foreach($field in 'image','original','candidate'){
        if($item[$field] -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Broken training example'}
    }
}
$holdoutPath=Join-Path $PSScriptRoot '../docs/LAND_OFFSETS_HOLDOUT.json'
if((Get-FileHash -LiteralPath $holdoutPath).Hash -ne 'b148662bfa8d50eea4b553d99660bc010474ca00ee000ebb39892114824f63d7'){
    throw 'Changed offset comparison'
}
$holdout=[IO.File]::ReadAllText($holdoutPath)|ConvertFrom-Json -AsHashtable
if($holdout.source -ne $offsetAudit -or $holdout.train -ne $d.train -or $holdout.groups -ne 414 -or
   $holdout.n -ne 9100 -or $holdout.classes.Count -ne 11){throw 'Offset comparison does not match training'}
$peerDigest='c80b4571c6f2934e1760269d3110b792012629f789b1af53278bfb7b218a32bc'
$peerPath=Join-Path $PSScriptRoot '../docs/LAND_PEERS_AUDIT.json'
if((Get-FileHash -LiteralPath $peerPath).Hash -ne $peerDigest){throw 'Changed training peer statistics'}
$peerStudy=[IO.File]::ReadAllText($peerPath)|ConvertFrom-Json -AsHashtable
if($peerStudy.source -ne $offsetAudit -or $peerStudy.train -ne $d.train -or $peerStudy.groups -ne 414 -or
   $peerStudy.n -ne 9100 -or $peerStudy.with_peers -ne 7031 -or $peerStudy.strata.weak.moved -ne 3318 -or
   $peerStudy.strata.weak_tight.moved -ne 2240){throw 'Unexpected peer cohort'}
$d.offsets=@{audit=$offsetSummary;items=$offsetPack['items'];holdout=$holdout;peers=$peerStudy}
Add-MapDecoderStudy 'land-registration' 'registration' '8a263250865aa3dff9c3e47bba3415a37e1303819b4edcdb221c7baf827f10c7' `
    $denseAudit @('same_area','to_rgb','to_center') 4552
if($d.registration.audit){
    $classPath=Join-Path $PSScriptRoot '../docs/REGISTRATION_CLASSES.json'
    if(Test-Path -LiteralPath $classPath){
        $remoteClass=(& $Connect -Command 'cd work/runs/maps-v1/registration-classes && sha256sum audit.json') -join ''
        $classDigest=(Get-FileHash -LiteralPath $classPath).Hash.ToLowerInvariant()
        $classResult=[IO.File]::ReadAllText($classPath)|ConvertFrom-Json -AsHashtable
        if($remoteClass.Trim() -ne "$classDigest  audit.json" -or
           $classDigest -ne '8224553490d79b7c4019483bd23f8c563b84edf6f3ee4eaa3aea6b2491edaec6' -or
           $classResult.audit -ne '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' -or
           $classResult.n -ne 1000 -or $classResult.groups -ne 79 -or $classResult.classes.Count -ne 10 -or
           $classResult.repeats -ne 2000 -or $classResult.seed -ne 42 -or $classResult.val -ne $d.registration.audit.val){
            throw 'Unverified registration class effects'
        }
        $d.registration.effectsByClass=$classResult.classes
    }
}
Add-MapDecoderStudy 'land-mixer' 'mixer' '92080cfca02d9203a23b38ac0bebe8c9633c246aebe6df98334ea71b2f6b1e83' `
    $denseAudit @('mix_fixed','mix_tile','mix_local') 4552
Add-MapDecoderStudy 'land-cross' 'cross' 'bc305e436aa400da23ac612ebafd635b878ca10ed95026284a12f119c9f1d329' `
    '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' @('raw_fixed','raw_local','center_fixed','center_local') 4552
Add-MapDecoderStudy 'land-group' 'groupOffsets' 'de9a7b877738a5c337310ce9e136fbb442ae4f4fbb326a7687ef38f61d0ac3f8' `
    '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' @('own_only','peer_tight','peer_all') 4552
Add-MapDecoderStudy 'land-context-v2' 'landContext' 'e7996d9c6e71068a54b7b379d6a07c0772fab871604b41d8494aae883e9e9b8a' `
    '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' @('cell_only','region_pool','region_area') 4552
Add-MapDecoderStudy 'land-lines' 'landLines' 'f237c4a9419080fd1bb6b3e59bca613d073f990374192f81b9a80dc23e511429' `
    '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' @('line_average','line_native','line_thin') 4552
Add-MapDecoderStudy 'land-contrast' 'landContrast' '0e9ddbecb4db163e6f2e04c1f169d6878ca1fbffb62b825af2713b680ba6c51e' `
    '1386dbe440a398a8f275ba98e7fa502cdf5cec469545eff5c77dc8087a622491' @('line_mass','line_pair') 4552
$childDigest='ae2361afdef0143a931ca95bc0db18af27e865523355f69a8f086c8add219143'
$childPath=Join-Path $PSScriptRoot '../docs/LAND_CHILDREN_AUDIT.json'
$childProof=@((& $Connect -Command 'cd work/runs/maps-v1/land-children 2>/dev/null || exit 0; test -s verified.sha256 || exit 0; sha256sum --check --status verified.sha256 && sha256sum verified.sha256 audit.json') -split '\r?\n'|Where-Object {$_})
if($childProof.Count -gt 0){
    if($childProof.Count -ne 2 -or $childProof[0] -ne '0055f82b4c5af25012ad3e34122ff03ddf1b53a87f5a6b10627906733682ad77  verified.sha256' -or
       $childProof[1] -ne "$childDigest  audit.json" -or (Get-FileHash -LiteralPath $childPath).Hash -ne $childDigest){
       throw 'Changed training label archive'
    }
    $childAudit=[IO.File]::ReadAllText($childPath)|ConvertFrom-Json -AsHashtable
    if($childAudit.n -ne 9100 -or $childAudit.scenes -ne 452 -or $childAudit.groups -ne 414 -or
       $childAudit.train -ne $d.train -or $childAudit.plan -ne 'a3fee7e9dbb89a9edffb39c4c7395a61290abfddb75fecd8479b3febf74c1fae' -or
       $childAudit.mapping.Count -ne 31 -or $childAudit.pixels.Count -ne 32 -or
       ($childAudit.pixels|Measure-Object -Sum).Sum -ne 2385510400){throw 'Different training label population'}
    $d.landChildren=$childAudit
    Add-MapDecoderStudy 'land-hierarchy' 'landHierarchy' '02f83ed79831c389424054b9f1f97d4a256bf50f774d496dc893f76ea9d08eae' `
        '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' @('hier_resume','hier_broad','hier_fine') 4552
}
Add-MapDecoderStudy 'land-presence' 'landPresence' '8a0d8db235e35ab78aa09f1cdc9f1fa74a7893e20feebef656e840daa1c1c595' `
    '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' @('presence_down','presence_up','presence_both') 4552
Add-MapDecoderStudy 'region-presence' 'regionPresence' 'ac09806cb45da1fd5e50af808be5c9e402bda9b46c58b114b0c4db18e506d0ba' `
    '83f47f44adf11b4a12e74d8c632a0147b3214c915bdc7ee53ae04c001d466275' @('support_tile','support_local','support_mean') 4552
Add-MapDecoderStudy 'land-overlap' 'landOverlap' '1dfcfe971298a5e0c7e08b2cb6d5c66332629d97e40ae672d126f1e939052cab' `
    '83f47f44adf11b4a12e74d8c632a0147b3214c915bdc7ee53ae04c001d466275' @('iou_flat','iou_far') 4552
Add-MapDecoderStudy 'land-paths' 'landPaths' 'd5555e84d94a81ddc2907ab6e4d2d9f8075920e46d48d5f5afc0681cc7c11d9e' `
    '405a3a46ece98d9467bdc184e272c14a2acc79b247416cd57f7b186da242b4ee' @('path_square','path_cross') 4552
Add-MapDecoderStudy 'land-rivals' 'landRivals' 'e73ed53d9d9b133663215f932f6f750d0296b5ea472e59d39719ca2e8385b2ef' `
    '4a946609dab1ea4d26953c796838cb14c33074ef3d532fc12d30e4b129582115' @('rival_pixel','rival_tile') 4552
$draft=(& $Connect -Command @'
cd work/runs/maps-v1/flux-draft 2>/dev/null || exit 0
if test -s plan.json; then
    sha256sum plan.json
    if test -s status.json; then
        base64 -w0 status.json
        printf '\n'
    fi
    if test -s audit.json; then
        sha256sum audit.json index.json private-gallery.json
    fi
fi
'@) -join "`n"
if($draft){
    $lines=@($draft -split '\r?\n'|Where-Object { $_ })
    $plan='2498383ecbc774c2347be2e908bfa3e0133c92acd85df47697bac910c4ef0e4d'
    if($lines[0] -ne "$plan  plan.json" -or $lines.Count -notin @(1,2,5)){
        throw 'Different FLUX editing plan'
    }
    $d.fluxDraft=@{n=0;total=178;complete=$false}
    if($lines.Count -ge 2){
        $st=ConvertFrom-MapPanelPayload $lines[1]
        if($st.plan -ne $plan -or $st.n -lt 1 -or $st.total -ne 178 -or $st.n -gt 178){
            throw 'Unverified map generation progress'
        }
        $d.fluxDraft.n=$st.n
    }
    if($lines.Count -eq 5){
        $d.fluxDraft.complete=$true
        $path=Join-Path $PSScriptRoot '../docs/FLUX_DRAFT_AUDIT.json'
        if(Test-Path -LiteralPath $path){
            $hash=(Get-FileHash -LiteralPath $path).Hash.ToLower()
            $a=[IO.File]::ReadAllText($path)|ConvertFrom-Json -AsHashtable
            if($d.fluxDraft.n -ne 178 -or $a.plan -ne $plan -or $a.n -ne 200 -or $a.unique -ne 178 -or
               $a.rows.Count -ne 5 -or $a.val -ne $d.aligned.val -or $lines[2] -ne "$hash  audit.json" -or
               $lines[3] -ne "$($a.index)  index.json" -or $lines[4] -ne "$($a.gallery)  private-gallery.json" -or
               $a.archive -ne '3749ae5da545f7f08c5d0587a049d37609f1fec38c53e0dc04b2e31dd492f0ef'){
                throw 'Different FLUX editing results'
            }
            $d.fluxDraft.audit=$a
            $dest=Join-Path $Dir 'private-flux-draft.json'
            if(!(Test-Path -LiteralPath $dest) -or (Get-FileHash -LiteralPath $dest).Hash -ne $a.gallery){
                $tmp="$dest.$PID.tmp"
                try {
                    & $Connect -Download work/runs/maps-v1/flux-draft/private-gallery.json -Destination $tmp
                    if((Get-FileHash -LiteralPath $tmp).Hash -ne $a.gallery){throw 'Different FLUX draft gallery'}
                    [IO.File]::Move($tmp,$dest,$true)
                } finally {
                    if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
                }
            }
            $views=[IO.File]::ReadAllText($dest)|ConvertFrom-Json -AsHashtable
            if($views.Count -ne 10 -or $d.fusionGallery.Count -ne 10){throw 'Incomplete draft gallery'}
            foreach($i in 0..9){
                if($views[$i].prompt -ne $d.fusionGallery[$i].prompt -or
                   $views[$i].draft -ne $d.fusionGallery[$i].arms.edge.map){
                    throw 'Mismatched expert draft'
                }
                foreach($field in 'raw','mapped','guarded'){
                    if($views[$i][$field] -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){
                        throw 'Different draft illustration'
                    }
                }
                [void]$views[$i].Remove('image')
                [void]$views[$i].Remove('truth')
                [void]$views[$i].Remove('draft')
            }
            $d.fluxDraft.gallery=$views
        }
    }
}
$alignPath=Join-Path $PSScriptRoot '../docs/FLUX_ALIGNMENT_AUDIT.json'
$alignPlan='ff44854c1ae93519e21b85cbee1239caa843028f169c9bf5198503d195bb6faf'
$readAlign=@'
cd work/runs/maps-v1/flux-alignment 2>/dev/null || exit 0
if test -s plan.json; then
    sha256sum plan.json
    if test -s status.json; then
        sha256sum ../flux-draft/audit.json
        base64 -w0 status.json
        printf '\n'
        if test -s verified.json; then
            sha256sum audit.json index.json private-gallery.json
            base64 -w0 verified.json
            printf '\n'
        fi
    fi
fi
'@
$lines=@((& $Connect -Command $readAlign) -split '\r?\n'|Where-Object {$_})
if($lines.Count){
    if($lines[0] -ne "$alignPlan  plan.json" -or $lines.Count -notin 1,3,7){
        throw 'Unexpected generated map correction plan'
    }
    $d.alignment=@{stage='waiting';n=0;total=178}
    if($lines.Count -ge 3){
        $st=ConvertFrom-MapPanelPayload $lines[2]
        if($st.config.plan -ne $alignPlan -or $st.n -lt 1 -or $st.n -gt 178 -or $st.total -ne 178 -or
           $lines[1] -ne "$($st.config.source)  ../flux-draft/audit.json"){
            throw 'Unmatched alignment inputs'
        }
        $d.alignment.n=$st.n
        $d.alignment.stage=if($st.n -eq 178){'review'}else{'running'}
    }
    if($lines.Count -eq 7 -and $d.fluxDraft.audit -and (Test-Path -LiteralPath $alignPath)){
        $verified=ConvertFrom-MapPanelPayload $lines[6]
        $v=[IO.File]::ReadAllText($alignPath)|ConvertFrom-Json -AsHashtable
        if($v.config.source -ne $st.config.source -or $v.config.plan -ne $alignPlan -or
           $v.config.source -ne (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/FLUX_DRAFT_AUDIT.json')).Hash -or
           $verified.config.source -ne $v.config.source -or $verified.config.plan -ne $alignPlan -or
           $verified.audit -ne (Get-FileHash -LiteralPath $alignPath).Hash -or $verified.gallery -ne $v.gallery -or
           $verified.index -ne $v.index -or $lines[3] -ne "$($verified.audit)  audit.json" -or
           $lines[4] -ne "$($v.index)  index.json" -or $lines[5] -ne "$($v.gallery)  private-gallery.json" -or
           $v.val -ne $d.fluxDraft.audit.val -or $v.n -ne 200 -or $v.unique -ne 178 -or $st.n -ne 178 -or
           $v.stats.overlap+$v.stats.outside -ne 46661632 -or $v.effects.Count -ne 10 -or $v.rows.Count -ne 10){
            throw 'Invalid map alignment audit'
        }
        foreach($k in 'edge','raw','guarded','local'){
            if($v.rows[$k].seven[0] -ne $d.fluxDraft.audit.rows[$k].seven[0] -or
               $v.rows[$k].seven[1] -ne $d.fluxDraft.audit.rows[$k].seven[1]){
                throw 'Changed map alignment baseline'
            }
        }
        $cache=Join-Path $Dir 'private-flux-alignment.json'
        if(!(Test-Path -LiteralPath $cache) -or (Get-FileHash -LiteralPath $cache).Hash -ne $v.gallery){
            $tmp="$cache.$PID.tmp"
            try {
                & $Connect -Download 'work/runs/maps-v1/flux-alignment/private-gallery.json' -Destination $tmp
                if((Get-FileHash -LiteralPath $tmp).Hash -ne $v.gallery){throw 'Unverified map registration gallery'}
                [IO.File]::Move($tmp,$cache,$true)
            } finally {
                if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
            }
        }
        $views=[IO.File]::ReadAllText($cache)|ConvertFrom-Json -AsHashtable
        if($views.Count -ne 10){throw 'Missing alignment views'}
        foreach($i in 0..9){
            $item=$views[$i]
            if($item.prompt -ne $d.fluxDraft.gallery[$i].prompt -or $item.shift.Count -ne 2 -or
               [Math]::Abs($item.shift[0]) -gt 16 -or [Math]::Abs($item.shift[1]) -gt 16){throw 'Different example'}
            foreach($field in 'registered','semantic','corrected'){
                if($item[$field] -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Missing corrected map'}
            }
        }
        $d.alignment=@{stage='complete';n=178;total=178;audit=$v;gallery=$views}
    }
}
if($d.alignment.audit){
    $guideLines=@((& $Connect -Command @'
cd work/runs/maps-v1/flux-guidance 2>/dev/null || exit 0
if test -s plan.json; then
    sha256sum plan.json smoke.json
    if test -s status.json; then
        base64 -w0 status.json
        printf '\n'
    fi
    if test -s verified.json; then
        sha256sum audit.json index.json private-gallery.json
        base64 -w0 verified.json
        printf '\n'
    fi
fi
'@) -split '\r?\n'|Where-Object {$_})
    if($guideLines.Count){
        $guidePlan='69a8dde2e0a005b2bc0bcd0899d61c0791fd5b1cb2448c604ad8b145ff63763f'
        if($guideLines.Count -notin 2,3,7 -or $guideLines[0] -ne "$guidePlan  plan.json" -or
           $guideLines[1] -ne 'd475fa2449ec24c3cd5a6e998268fed6ee82e5353178c8682591b00a9424a500  smoke.json'){
            throw 'Different guided generation experiment'
        }
        $d.guidance=@{arm='vae';n=0;total=178;verified=$false}
        if($guideLines.Count -ge 3){
            $statusG=ConvertFrom-MapPanelPayload $guideLines[2]
            if($statusG.plan -ne $guidePlan -or $statusG.total -ne 178 -or $statusG.n -lt 1 -or
               $statusG.n -gt 178 -or $statusG.arm -notin 'vae','first','anchored'){throw 'Wrong generation stage'}
            $d.guidance.arm=$statusG.arm
            $d.guidance.n=$statusG.n
        }
        if($guideLines.Count -eq 7){
            $markG=ConvertFrom-MapPanelPayload $guideLines[6]
            if($statusG.arm -ne 'anchored' -or $statusG.n -ne 178 -or $markG.plan -ne $guidePlan -or
               $guideLines[3] -ne "$($markG.audit)  audit.json" -or $guideLines[4] -ne "$($markG.index)  index.json" -or
               $guideLines[5] -ne "$($markG.gallery)  private-gallery.json"){throw 'Guidance verification mismatch'}
            $d.guidance.verified=$true
            $guidePath=Join-Path $PSScriptRoot '../docs/FLUX_GUIDANCE_AUDIT.json'
            if(Test-Path -LiteralPath $guidePath){
                $trialG=[IO.File]::ReadAllText($guidePath)|ConvertFrom-Json -AsHashtable
                if((Get-FileHash -LiteralPath $guidePath).Hash -ne $markG.audit -or
                   $trialG.plan -ne $guidePlan -or $trialG.source -ne '7ca7a41016b0e4ebe1220da519cddcaf8a7c8419c687eb1e579e11d2bda57faa' -or
                   $trialG.val -ne $d.fluxDraft.audit.val -or $trialG.index -ne $markG.index -or
                   $trialG.gallery -ne $markG.gallery -or $trialG.rows.Count -ne 11 -or $trialG.effects.Count -ne 11 -or
                   $trialG.n -ne 200 -or $trialG.unique -ne 178 -or $trialG.groups -ne 75){throw 'Different guidance trial'}
                foreach($arm in 'edge','local','raw','guarded','vae','first','anchored','vae_guard','first_guard','anchored_guard','rotated'){
                    $rG=$trialG.rows[$arm]
                    if($rG.seven.Count -ne 2 -or $rG.matrix.Count -ne 11 -or
                       $rG.wrong -ne $trialG.rows.edge.wrong+$rG.edits.damaged-$rG.edits.corrected){throw 'Incorrect map totals'}
                    if($arm -in 'edge','local','raw','guarded'){
                        if($rG.seven[0] -ne $d.fluxDraft.audit.rows[$arm].seven[0] -or
                           $rG.seven[1] -ne $d.fluxDraft.audit.rows[$arm].seven[1]){throw 'Changed map control'}
                    }
                }
                $cache=Join-Path $Dir 'private-flux-guidance.json'
                if(!(Test-Path -LiteralPath $cache) -or (Get-FileHash -LiteralPath $cache).Hash -ne $markG.gallery){
                    $tmp="$cache.$PID.tmp"
                    try {
                        & $Connect -Download 'work/runs/maps-v1/flux-guidance/private-gallery.json' -Destination $tmp
                        if((Get-FileHash -LiteralPath $tmp).Hash -ne $markG.gallery){throw 'Unverified guidance gallery'}
                        [IO.File]::Move($tmp,$cache,$true)
                    } finally {
                        if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
                    }
                }
                $views=[IO.File]::ReadAllText($cache)|ConvertFrom-Json -AsHashtable
                if($views.Count -ne 10){throw 'Missing guidance examples'}
                foreach($i in 0..9){
                    if($views[$i].prompt -ne $d.fluxDraft.gallery[$i].prompt){throw 'Different guidance prompt'}
                    foreach($field in 'vae','first','anchored','mapped','guarded'){
                        if($views[$i][$field] -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Missing guidance map'}
                    }
                }
                $d.guidance.audit=$trialG
                $d.guidance.gallery=$views
            }
        }
    }
}
$latentLines=@((& $Connect -Command @'
cd work/runs/maps-v1 || exit 0
if test -s land-latent/smoke.json && test -s label-latents/progress.json; then
    sha256sum label-latents/{plan,pilot}.json land-latent/{plan,smoke}.json
    for p in label-latents/progress.json label-latents/checked.json land-latent/status.json;do
        if test -s "$p";then base64 -w0 "$p";else printf waiting;fi
        printf '\n'
    done
    if test -s land-latent/verified.sha256;then
        cd land-latent
        sha256sum --check --status verified.sha256 || exit 1
        sha256sum audit.json
    fi
fi
'@) -split '\r?\n' |Where-Object {$_})
if($latentLines.Count){
    $targetPlan='d4489c8354d95bd1e8c5c537b04183fd2d4fbfb1d159b0941b747441c87e0ef7'
    $targetTest='01f59d6609b430fc886c0f270f17f8766407a5ace582786bc5c6582755d46b60'
    $latentPlan='0582a6f2a7badc8dd74f6c5cbd5810a64cf0d0fac3aedb5a5d0e84e19a09f01d'
    if($latentLines.Count -notin 7,8 -or $latentLines[0] -ne "$targetPlan  label-latents/plan.json" -or
        $latentLines[1] -ne "$targetTest  label-latents/pilot.json" -or
        $latentLines[2] -ne "$latentPlan  land-latent/plan.json" -or
        $latentLines[3] -ne 'c9cf5e88b5761522c05bc2e77760f0bf3313994aa03fc37ca00dd013e88d671d  land-latent/smoke.json'){
        throw 'Unexpected supervised latent generation study'
    }
    $encoded=ConvertFrom-MapPanelPayload $latentLines[4]
    if($encoded.plan -ne $targetPlan -or $encoded.total -ne 9100 -or $encoded.n -lt 2 -or
        $encoded.n -gt 9100 -or $encoded.n%2){throw 'Invalid label count'}
    $d.latent=@{stage='encode';n=$encoded.n;total=9100;verified=$false}
    if($latentLines[5] -ne 'waiting'){
        $binding=ConvertFrom-MapPanelPayload $latentLines[5]
        if($binding.plan -ne $targetPlan -or $binding.pilot -ne $targetTest -or
            $binding.index -cnotmatch '^[a-f0-9]{64}$' -or $binding.n -ne 9100 -or $encoded.n -ne 9100){
            throw 'Incomplete training label index'
        }
        $d.latent.stage='checked'
    }
    if($latentLines[6] -ne 'waiting'){
        $synth=ConvertFrom-MapPanelPayload $latentLines[6]
        $totals=@{train=4552;validation=500;complete=1000}
        if($d.latent.stage -ne 'checked' -or $synth.plan -ne $latentPlan -or $synth.train -ne $d.train -or
            $synth.val -ne $d.scaleSegment.val -or !$totals.ContainsKey($synth.stage) -or
            $synth.total -ne $totals[$synth.stage] -or $synth.n -lt 1 -or $synth.n -gt $synth.total){
            throw 'Invalid supervised map progress'
        }
        $d.latent=@{stage=$synth.stage;n=$synth.n;total=$synth.total;verified=$false}
    }
    if($latentLines.Count -eq 8){
        if($d.latent.stage -ne 'complete' -or $d.latent.n -ne 1000 -or
           $latentLines[7] -cnotmatch '^([0-9a-f]{64})  audit\.json$'){throw 'Incomplete latent map audit'}
        $latentDigest=$Matches[1]
        Add-MapDecoderStudy 'land-latent' 'latentDecoded' $latentPlan $supportAudit @('semantic','palette','generated','rotated') 4552
        if(!$d.latentDecoded.audit){throw 'Unverified latent maps'}
        $d.latent.verified=$true
        Add-MapDecoderStudy 'land-code-loss' 'codeLoss' '1460f44f0ac1e357a82a41cecff8b09e61097df564b06689a4a8d7f8cfc66c1c' `
            $latentDigest @('code_plain','code_boundary','code_class','code_joint') 4552
        Add-MapDecoderStudy 'palette-guidance-v3' 'paletteGuide' '2436990acb2246d0c75f8644361494319f69f08fe3fd3ef1897d1adb5ccb964b' `
            'bf75b1d9072157df5028d2b82008309b6c3621cec7b8a2a26089696766ce723b' @('original_sharp','center_soft','center_sharp') 4552
        Add-MapDecoderStudy 'generated-reader' 'generatedReader' 'd1534445870a21ebe2d666efb3d48757c1ed4040f8e9b8067925d0cc71149f45' `
            'c399c221d10d9ef0948d5ec5dd272ebc74c0f20f9ed13ac943843c61efd427a4' @('read_label','read_generated','read_neighbors') 4552
        Add-MapDecoderStudy 'map-registration' 'mapRegistration' '7b0858a0a4280ffbb439015b7fa84eedbd6a8b1099170553a7c07333c5f146da' `
            'c399c221d10d9ef0948d5ec5dd272ebc74c0f20f9ed13ac943843c61efd427a4' @('map_area','map_center','map_fine') 4552
        Add-MapDecoderStudy 'path-palette' 'pathPalette' '6e8b0176f6a6bcc24004526b6cc2aeba7e2d556b0dc1abb02e178014fa46805a' `
            'b312ff749f45892cfaad1d1c2d749355cd4fe3ae3997e0057772f02b8f6baacc' @('path_soft','path_hard') 4552
        Add-MapDecoderStudy 'path-reader' 'pathReader' '44e82992b9f4de06ecfcc680802171662b2c4f0794567a361031cdef4997dd69' `
            'eed48a3b1502fbc26a59595e665ba7671cdc7e6c9c2fd861ff774ce62bb3798a' @('prior_skip','map_skip','map_only') 4552
        Add-MapDecoderStudy 'registered-reader' 'registeredReader' 'c7dfbae1f7ec2fabb6b30d66059f3f5608678129d36feb5f1fe125acc0cc3df7' `
            'b312ff749f45892cfaad1d1c2d749355cd4fe3ae3997e0057772f02b8f6baacc' @('decode_area','decode_center','decode_fine','decode_paired') 4552
        $pLines=@((& $Connect -Command @'
cd work/runs/maps-v1/latent-projection 2>/dev/null || exit 0
test -s plan.json || exit 0
sha256sum plan.json
if test -s verified.sha256;then
    sha256sum --check --status verified.sha256 || exit 1
    sha256sum index.json scores.json private-gallery.json private-raw.json audit.json
    base64 -w0 audit.json
    printf '\n'
fi
'@) -split '\r?\n' |Where-Object {$_})
        $pPlan='89251b3025ad41d795459bc0217e0bf341d5ff355819e8e1f873c50d8a7d1d07'
        if($pLines.Count){
            if($pLines.Count -notin 1,7 -or $pLines[0] -ne "$pPlan  plan.json"){throw 'Invalid projection plan'}
            $d.latent.projection='pending'
        }
        if($pLines.Count -eq 7){
            $review=ConvertFrom-MapPanelPayload $pLines[6]
            $parent=$d.latentDecoded.audit
            if($pLines[1] -ne "$($review.index)  index.json" -or $pLines[2] -ne "$($review.scores)  scores.json" -or
               $pLines[3] -ne "$($review.gallery)  private-gallery.json" -or $pLines[4] -ne "$($review.raw)  private-raw.json" -or
               $pLines[5] -cne '65c6bb29b2be250df3ceec9a4c8c25405cafb58ce478dc7474f6bd5af8a5448e  audit.json' -or
               $pLines[5] -ne "$((Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LATENT_PROJECTION_AUDIT.json')).Hash)  audit.json" -or
               $review.plan -ne $pPlan -or
               $review.val -ne $parent.val -or $review.train -ne $d.train -or $review.reference -ne $latentDigest -or
               $review.parent_scores -ne $parent.scores -or $review.weights -ne $parent.weights -or
               $review.rows.Count -ne 7 -or $review.effects.Count -ne 10 -or $review.n -ne 1000 -or
               $review.unique -ne 500 -or $review.groups -ne 79){throw 'Incomplete map projection comparison'}
            $projectedArms=@('supported','projected','strict','rotated_strict')
            foreach($arm in $projectedArms){
                if($review.rows[$arm].counts.Count -ne 10){throw 'Missing projected classes'}
            }
            Import-VerifiedMapGallery 'latent-projection' $review.gallery $review.scores $projectedArms
            $f=Join-Path $Dir 'private-latent-raw.json'
            if(!(Test-Path -LiteralPath $f) -or (Get-FileHash -LiteralPath $f).Hash -ne $review.raw){
                $tmp="$f.$PID.tmp"
                try {
                    & $Connect -Download 'work/runs/maps-v1/latent-projection/private-raw.json' -Destination $tmp
                    if((Get-FileHash -LiteralPath $tmp).Hash -ne $review.raw){throw 'Changed raw maps'}
                    [IO.File]::Move($tmp,$f,$true)
                } finally {
                    if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
                }
            }
            $previews=[IO.File]::ReadAllText($f)|ConvertFrom-Json -AsHashtable
            if($previews.source -ne $parent.gallery -or $previews['items'].Count -ne 10){throw 'Wrong map examples'}
            foreach($record in $previews['items']){
                foreach($arm in 'palette','generated','rotated'){
                    if($record[$arm] -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Invalid generated image'}
                }
            }
            $d.latent.projection='verified'
            $d.latentDecoded.raw=$previews['items']
            $d.latentDecoded.projection=$review
        }
    }
}
$checkedFile=Join-Path $PSScriptRoot '../docs/LAND_CODE_CHECK_AUDIT.json'
if($d.codeLoss.audit -and $d.latentDecoded.projection -and (Test-Path -LiteralPath $checkedFile)){
    $command='cd work/runs/maps-v1/land-code-check && test "$(wc -l < verified.sha256)" -eq 6 && sha256sum -c --status verified.sha256 && sha256sum plan.json index.json scores.json audit.json private-gallery.json private-raw.json'
    $proof=@((& $Connect -Command $command) -split '\r?\n' | Where-Object { $_ })
    $a=[IO.File]::ReadAllText($checkedFile)|ConvertFrom-Json -AsHashtable
    if($proof.Count -ne 6 -or $a.plan -ne 'ecfc2c2a02f7e552a10a5186f2dd58218a2949edf7f855dc4d6914483b301d75' -or
       $a.source -ne 'bf75b1d9072157df5028d2b82008309b6c3621cec7b8a2a26089696766ce723b' -or
       $a.projection -ne '65c6bb29b2be250df3ceec9a4c8c25405cafb58ce478dc7474f6bd5af8a5448e' -or
       $a.source_scores -ne $d.codeLoss.audit.scores -or $a.weights -ne $d.codeLoss.audit.weights -or
       $a.train -ne $d.train -or $a.val -ne $d.aligned.val -or $a.n -ne 1000 -or $a.unique -ne 500 -or
       $a.groups -ne 79 -or $a.rows.Count -ne 6 -or $a.effects.Count -ne 7 -or $a.edits.Count -ne 2 -or
       $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$($a.index)  index.json" -or
       $proof[2] -ne "$($a.scores)  scores.json" -or
       $proof[3] -ne "$((Get-FileHash -LiteralPath $checkedFile).Hash)  audit.json" -or
       $proof[4] -ne "$($a.gallery)  private-gallery.json" -or $proof[5] -ne "$($a.raw)  private-raw.json"){
        throw 'Unverified paired color checks'
    }
    foreach($name in 'semantic','strict','code_plain','code_boundary'){
        $ref=if($name -eq 'strict'){$d.latentDecoded.projection.rows.strict}else{$d.codeLoss.audit.rows[$name]}
        foreach($j in 0,1){
            if($a.rows[$name].seven[$j] -ne $ref.seven[$j]){throw 'Mismatched generation baseline'}
        }
    }
    Import-VerifiedMapGallery 'land-code-check' $a.gallery $a.scores @('checked_plain','checked_boundary')
    Import-VerifiedColorPreviews 'land-code-check' $a.raw $a.source @('code_plain','code_boundary','code_class','code_joint')
    $d.codeCheck=$a
}
$joinedFile=Join-Path $PSScriptRoot '../docs/SAM_CODE_CHECK_AUDIT.json'
if($d.codeCheck -and $d.registration.audit -and $d.mixer.audit -and (Test-Path -LiteralPath $joinedFile)){
    $command='cd work/runs/maps-v1/sam-code-check && test "$(wc -l < verified.sha256)" -eq 5 && sha256sum -c --status verified.sha256 && sha256sum plan.json index.json scores.json audit.json private-gallery.json'
    $verified=@((& $Connect -Command $command) -split '\r?\n' | Where-Object { $_ })
    $a=[IO.File]::ReadAllText($joinedFile)|ConvertFrom-Json -AsHashtable
    if($verified.Count -ne 5 -or $a.plan -ne '0d65bcea6cb42e7539a1849fb40f2468e928c26f0ae52edf0a6d1bae5fe3836b' -or
       $a.reference -ne (Get-FileHash -LiteralPath $checkedFile).Hash -or
       $a.val -ne $d.aligned.val -or $a.train -ne $d.train -or $a.n -ne 1000 -or $a.unique -ne 500 -or
       $a.groups -ne 79 -or $a.rows.Count -ne 7 -or $a.effects.Count -ne 8 -or $a.edits.Count -ne 4 -or
       $a.weights -ne $d.codeLoss.audit.weights -or $a.sam_weights.to_center -ne $d.registration.audit.weights -or
       $a.sam_weights.mix_local -ne $d.mixer.audit.weights -or $verified[0] -ne "$($a.plan)  plan.json" -or
       $verified[1] -ne "$($a.index)  index.json" -or $verified[2] -ne "$($a.scores)  scores.json" -or
       $verified[3] -ne "$((Get-FileHash -LiteralPath $joinedFile).Hash)  audit.json" -or
       $verified[4] -ne "$($a.gallery)  private-gallery.json"){throw 'Unverified SAM map check'}
    $refs=@{mix_local=$d.mixer.audit.rows.mix_local;to_center=$d.registration.audit.rows.to_center;
            checked_boundary=$d.codeCheck.rows.checked_boundary}
    foreach($arm in $refs.Keys){
        foreach($j in 0,1){
            if($a.rows[$arm].seven[$j] -ne $refs[$arm].seven[$j]){throw 'Different SAM comparison control'}
        }
    }
    Import-VerifiedMapGallery 'sam-code-check' $a.gallery $a.scores @('to_center_plain','to_center_boundary','mix_local_plain','mix_local_boundary')
    $d.samCodeCheck=$a
}
$reviewFile=Join-Path $PSScriptRoot '../docs/PALETTE_REVIEW_AUDIT.json'
if($d.paletteGuide.audit -and $d.samCodeCheck -and (Test-Path -LiteralPath $reviewFile)){
    $command='cd work/runs/maps-v1/palette-review && test "$(wc -l < verified.sha256)" -eq 6 && sha256sum -c --status verified.sha256 && sha256sum plan.json index.json scores.json audit.json private-gallery.json private-raw.json'
    $proof=@((& $Connect -Command $command) -split '\r?\n' | Where-Object { $_ })
    $a=[IO.File]::ReadAllText($reviewFile)|ConvertFrom-Json -AsHashtable
    $source=$d.paletteGuide.audit
    if($proof.Count -ne 6 -or $a.plan -ne '80b12eedf2267628e95937fed9d918b0df9192b9e4f3236805b1503087585dbf' -or
       $a.reference -ne 'c399c221d10d9ef0948d5ec5dd272ebc74c0f20f9ed13ac943843c61efd427a4' -or
       $a.control -ne (Get-FileHash -LiteralPath $joinedFile).Hash -or
       $a.source_scores -ne $source.scores -or $a.weights -ne $source.weights -or
       $a.train -ne $d.train -or $a.val -ne $d.aligned.val -or $a.groups -ne 79 -or $a.unique -ne 500 -or
       $a.n -ne 1000 -or $a.effects.Count -ne 11 -or $a.rows.Count -ne 8 -or $a.edits.Count -ne 3 -or
       $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$($a.index)  index.json" -or
       $proof[2] -ne "$($a.scores)  scores.json" -or
       $proof[3] -ne "$((Get-FileHash -LiteralPath $reviewFile).Hash)  audit.json" -or
       $proof[4] -ne "$($a.gallery)  private-gallery.json" -or $proof[5] -ne "$($a.raw)  private-raw.json"){
        throw 'Unverified map review'
    }
    $guides=@('original_sharp','center_soft','center_sharp')
    foreach($name in @('to_center','to_center_boundary')+$guides){
        $ref=if($name -eq 'to_center_boundary'){$d.samCodeCheck.rows[$name]}else{$source.rows[$name]}
        foreach($j in 0,1){
            if($a.rows[$name].seven[$j] -ne $ref.seven[$j]){throw 'Different review baseline'}
        }
    }
    $guarded=@($guides|ForEach-Object {"guard_$_"})
    foreach($name in $guarded){
        if(!$a.effects["$name − to_center_boundary"] -or !$a.effects["$name − to_center"] -or
           !$a.effects["$name − $($name.Substring(6))"] -or $a.edits[$name].valid -ne $source.edits.center_sharp.valid){
            throw 'Different map contrasts'
        }
    }
    Import-VerifiedMapGallery 'palette-review' $a.gallery $a.scores $guarded
    Import-VerifiedColorPreviews 'palette-review' $a.raw $a.reference $guides
    $d.paletteReview=$a
}
$registeredFile=Join-Path $PSScriptRoot '../docs/REGISTERED_REVIEW_AUDIT.json'
if($d.paletteReview -and $d.mapRegistration.audit){
    $command=@'
cd work/runs/maps-v1/registered-review 2>/dev/null || exit 0
test -s plan.json || exit 0
sha256sum plan.json
find . -maxdepth 1 -name '*.npz' -type f | wc -l
if test -s verified.sha256; then
  test "$(wc -l < verified.sha256)" -eq 6 && sha256sum -c --status verified.sha256 || exit 1
  sha256sum index.json scores.json audit.json private-gallery.json private-raw.json
fi
'@
    $proof=@((& $Connect -Command $command) -split '\r?\n' | Where-Object { $_ })
    $expected='7a22140f3e06c1db1c01e437d88d8a9a6c58fb56734b3185e756b8b74872f4b8'
    if($proof.Count){
        if($proof.Count -notin 2,7 -or $proof[0] -ne "$expected  plan.json" -or
           $proof[1] -notmatch '^\d{1,3}$' -or [int]$proof[1] -gt 500){throw 'Incorrect registered review'}
        $d.registeredReview=@{n=[int]$proof[1];total=500}
    }
    if($proof.Count -eq 7 -and (Test-Path -LiteralPath $registeredFile)){
        $a=[IO.File]::ReadAllText($registeredFile)|ConvertFrom-Json -AsHashtable
        $source=$d.mapRegistration.audit
        if($a.plan -ne $expected -or $d.registeredReview.n -ne 500 -or
           $a.reference -ne 'b312ff749f45892cfaad1d1c2d749355cd4fe3ae3997e0057772f02b8f6baacc' -or
           $a.control -ne '1716a29b10359e71033985c6708eb50d19eda536187ef1d31d23b77ee8cffea8' -or
           $a.source_scores -ne $source.scores -or $a.weights -ne $source.weights -or
           $a.train -ne $d.train -or $a.val -ne $d.aligned.val -or $a.groups -ne 79 -or $a.unique -ne 500 -or
           $a.n -ne 1000 -or $a.effects.Count -ne 14 -or $a.rows.Count -ne 9 -or $a.edits.Count -ne 3 -or
           !$a.effects['guard_map_center − guard_map_area'] -or !$a.effects['guard_map_fine − guard_map_center'] -or
           $proof[2] -ne "$($a.index)  index.json" -or $proof[3] -ne "$($a.scores)  scores.json" -or
           $proof[4] -ne "$((Get-FileHash -LiteralPath $registeredFile).Hash)  audit.json" -or
           $proof[5] -ne "$($a.gallery)  private-gallery.json" -or $proof[6] -ne "$($a.raw)  private-raw.json"){
            throw 'Unverified registered review'
        }
        $names=@('map_area','map_center','map_fine')
        $controls=@('to_center','to_center_boundary','guard_center_sharp')
        foreach($k in $controls+$names){
            $ref=if($k -in $controls){$d.paletteReview.rows[$k]}else{$source.rows[$k]}
            foreach($j in 0,1){
                if($a.rows[$k].seven[$j] -ne $ref.seven[$j]){throw 'Changed review comparison'}
            }
        }
        foreach($name in $names){
            $k="guard_$name"
            foreach($other in $controls+@($name)){
                if(!$a.effects["$k − $other"]){throw 'Missing review contrast'}
            }
            $e=$a.edits[$k]
            $net=0
            foreach($i in 0..10){$net+=$a.rows[$k].matrix[$i][$i]-$a.rows.to_center.matrix[$i][$i]}
            if($e.valid -ne $source.edits[$name].valid -or $e.corrected-$e.damaged -ne $net -or
               $e.corrected+$e.damaged -gt $e.changed){throw 'Wrong registered review changes'}
        }
        Import-VerifiedMapGallery 'registered-review' $a.gallery $a.scores @($names|ForEach-Object {"guard_$_"})
        Import-VerifiedColorPreviews 'registered-review' $a.raw $a.reference $names
        $d.registeredReview.audit=$a
    }
}
$pathReviewFile=Join-Path $PSScriptRoot '../docs/PATH_REVIEW_AUDIT.json'
if($d.latentDecoded -and $d.pathPalette.audit){
    $command=@'
cd work/runs/maps-v1/path-review 2>/dev/null || exit 0
test -s plan.json || exit 0
sha256sum plan.json
find . -maxdepth 1 -name '*.npz' -type f | wc -l
if test -s verified.sha256; then
  test "$(wc -l < verified.sha256)" -eq 6 && sha256sum -c --status verified.sha256 || exit 1
  sha256sum index.json scores.json audit.json private-gallery.json private-raw.json
fi
'@
    $proof=@((& $Connect -Command $command) -split '\r?\n' | Where-Object { $_ })
    $expected='9613b8688935a14c3d82850e548ed4f373396bec6114ddbb2baba176c287530e'
    if($proof.Count){
        if($proof.Count -notin 2,7 -or $proof[0] -ne "$expected  plan.json" -or
           $proof[1] -notmatch '^\d{1,3}$' -or [int]$proof[1] -gt 500){throw 'Incorrect multiscale palette review'}
        $d.pathReview=@{n=[int]$proof[1];total=500}
    }
    if($proof.Count -eq 7 -and (Test-Path -LiteralPath $pathReviewFile)){
        $a=[IO.File]::ReadAllText($pathReviewFile)|ConvertFrom-Json -AsHashtable
        $source=$d.pathPalette.audit
        if($a.plan -ne $expected -or $d.pathReview.n -ne 500 -or
           $a.reference -ne 'eed48a3b1502fbc26a59595e665ba7671cdc7e6c9c2fd861ff774ce62bb3798a' -or
           $a.guide -ne $source.guide -or
           $a.source_scores -ne $source.scores -or $a.weights -ne $source.weights -or
           $a.train -ne $d.train -or $a.val -ne $d.aligned.val -or $a.groups -ne 79 -or $a.unique -ne 500 -or
           $a.n -ne 1000 -or $a.effects.Count -ne 11 -or $a.rows.Count -ne 7 -or $a.edits.Count -ne 4 -or
           !$a.effects['local_hard − near_hard'] -or !$a.effects['agree_local − local_hard'] -or !$a.effects['local_hard − local_soft'] -or
           $proof[2] -ne "$($a.index)  index.json" -or $proof[3] -ne "$($a.scores)  scores.json" -or
           $proof[4] -ne "$((Get-FileHash -LiteralPath $pathReviewFile).Hash)  audit.json" -or
           $proof[5] -ne "$($a.gallery)  private-gallery.json" -or $proof[6] -ne "$($a.raw)  private-raw.json"){
            throw 'Unverified multiscale palette review'
        }
        $branches='near_hard','local_hard','local_soft','agree_local'
        foreach($k in 'path_square','path_soft','path_hard'){
            $ref=$source.rows[$k]
            foreach($name in $ref.counts.Keys){
                foreach($item in $ref.counts[$name].Keys){
                    if($a.rows[$k].counts[$name][$item] -ne $ref.counts[$name][$item]){throw 'Changed palette control'}
                }
            }
        }
        foreach($k in $branches){
            $ref=if($k -eq 'local_soft'){'path_soft'}else{'path_hard'}
            if(!$a.effects["$k − path_square"] -or !$a.effects["$k − $ref"]){throw 'Missing palette contrast'}
            $v=$a.edits[$k]
            $net=0
            foreach($i in 0..10){$net+=$a.rows[$k].matrix[$i][$i]-$a.rows.path_square.matrix[$i][$i]}
            if($v.valid -ne $source.edits.path_hard.valid -or $v.band -ne $source.edits.path_hard.band -or
               $v.corrected-$v.damaged -ne $net -or $v.corrected+$v.damaged -gt $v.changed -or
               $v.band_before -ne $a.edits.local_hard.band_before -or
               $v.band_wrong -ne $v.band_before+$v.band_damaged-$v.band_corrected){
                throw 'Incorrect palette review totals'
            }
        }
        Import-VerifiedMapGallery 'path-review' $a.gallery $a.scores $branches
        Import-VerifiedColorPreviews 'path-review' $a.raw $a.reference @('path_soft','path_hard')
        $d.pathReview.audit=$a
    }
}
$transfer=(& $Connect -Command @'
cd work/runs/maps-v1/transfer-fusion/land 2>/dev/null || exit 0
if test -s status.json; then
    sha256sum plan.json
    base64 -w0 status.json
    printf '\n'
    if test -s checked.json; then
        sha256sum export.json index.json
        base64 -w0 export.json
        printf '\n'
        base64 -w0 checked.json
        printf '\n'
    fi
fi
'@) -join "`n"
if($transfer){
    $lines=@($transfer -split '\r?\n'|Where-Object { $_ })
    $plan='f11efe36f85cd8a613bfdb74a55d73cf3e954d320c27ea1bc994658d87423240'
    $st=ConvertFrom-MapPanelPayload $lines[1]
    if($lines[0] -ne "$plan  plan.json" -or $st.plan -ne $plan -or $st.total -ne 9100 -or
       $st.n -le 0 -or $st.n -gt 9100 -or $st.stage -notin @('export','audit','complete')){
        throw 'Different fusion supervision plan'
    }
    if($st.stage -eq 'complete'){
        if($lines.Count -ne 6 -or $st.n -ne 9100){throw 'Unfinished supervision audit'}
        $meta=ConvertFrom-MapPanelPayload $lines[4]
        $a=ConvertFrom-MapPanelPayload $lines[5]
        if($a.plan -ne $plan -or $a.train -ne $d.train -or $a.n -ne 9100 -or $a.queries -ne 18200 -or
           $a.probes -ne 32 -or $a.classes.Count -ne 10 -or $meta.plan -ne $plan -or $meta.train -ne $a.train -or
           $meta.teacher -ne $a.teacher -or $a.teacher -ne $d.fusionAudit.weights -or $meta.n -ne 9100 -or
           $lines[2] -ne "$($a.export)  export.json" -or $lines[3] -ne "$($meta.sha)  index.json"){
            throw 'Unverified training probabilities'
        }
        $st.audit=$a
    }
    $d.fusionTeacher=$st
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
    foreach($modelName in 'tiles','direct','semantic','flow','transport'){
        $r=$s.rows[$modelName]
        if($r.weight -ne $d.audit.rows[$modelName].weight -or
           $r.blank+$r.disjoint -ne $r.small_miss -or 875+$r.lost-$r.gained -ne $r.small_miss -or
           $r.empty_fp+$r.small_fp+$r.larger_fp -ne $r.fp){throw 'Inconsistent change strata'}
    }
    $d.strata=$s.rows
}
$panelsFile=Join-Path $PSScriptRoot '../docs/MAP_PANELS.json'
if($d.strata -and $d.flux.n -eq 200 -and $d.guide180.rows -and (Test-Path -LiteralPath $panelsFile)){
    $panels=[IO.File]::ReadAllText($panelsFile)|ConvertFrom-Json -AsHashtable
    $flow=$panels.change
    $land=$panels.land
    if($flow.weight -ne $d.strata.transport.weight -or $flow.n -ne 544 -or
       $flow.plan -ne 'b7498b4c6fb80917e4500999f60b9b4a4fb3d202cf6a472021ae9b2ee8b9d6c0' -or
       $land.parent -ne $d.joint.tiles.sha256 -or $land.n -ne $d.flux.n -or
       $land.unique -ne $d.flux.unique -or $land.metrics -ne $d.guide180.metrics -or
       $land.labels.Count -ne 11 -or $land.matrices.Count -ne 2){throw 'Unmatched diagnostic panels'}
    foreach($mode in 'final','limited','prior','preflow','gpu'){
        if($flow.rows.empty[$mode].n -ne 160 -or $flow.rows.tiny[$mode].n -ne 96 -or
           $flow.rows.small[$mode].n -ne 224 -or $flow.rows.larger[$mode].n -ne 160){throw 'Different flow subset'}
    }
    foreach($mode in 'guided','restricted','boundary','smooth'){
        $counts=$land.distance[$mode]
        $expected=$d.guide180.rows[$mode]
        if($counts.near_correct+$counts.far_correct -ne $expected.corrected -or
           $counts.near_wrong+$counts.far_wrong -ne $expected.damaged){throw 'Invalid boundary edit totals'}
    }
    $d.panels=$panels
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
$balancePlan='d8b785f39681ecfbc38faa598e0896e2652c5a6bb4468846a3034b139dd429a7'
$balanceStatus=(& $Connect -Command @'
if test -s work/runs/maps-v1/cd-balance/smoke.json; then
    cd work/runs/maps-v1/cd-balance
    sha256sum plan.json
    if test -s inference.json; then sha256sum inference.json; fi
    for p in smoke train inference progress{0..7}; do
        if test -s "$p.json"; then
            printf '%s ' "$p"
            base64 -w0 "$p.json"
            printf '\n'
        fi
    done
fi
'@) -join "`n"
if($balanceStatus){
    $lines=@($balanceStatus -split '\r?\n'|Where-Object {$_})
    if($lines[0] -ne "$balancePlan  plan.json"){throw 'Changed temporal balance plan'}
    $states=@{}
    $binding=$null
    foreach($row in ($lines|Select-Object -Skip 1)){
        if($row -cmatch '^([0-9a-f]{64})  inference.json$'){$binding=$Matches[1]}
        elseif($row -cmatch '^(smoke|train|inference|progress[0-7]) (\S+)$'){
            $states[$Matches[1]]=ConvertFrom-MapPanelPayload $Matches[2]
        }else{throw 'Bad balance status'}
    }
    $s=$states.smoke
    if($s.plan -ne $balancePlan -or !$s.resume -or !$s.symmetric -or $s.n -ne 16){throw 'Incomplete temporal check'}
    $b=@{step=0;validated=0;stage='train'}
    if($states.train){
        $t=$states.train
        if($t.plan -ne $balancePlan -or $t.total -ne 3300 -or $t.n -lt 1 -or $t.n -gt 3300 -or
           $t.loss.Count -ne 4){throw 'Bad temporal training status'}
        $b.step=$t.n
    }
    if($binding){
        $v=$states.inference
        if($v.plan -ne $balancePlan -or $v.steps -ne 3300 -or $b.step -ne 3300 -or
           $v.weights -cnotmatch '^[a-f0-9]{64}$'){throw 'Unverified temporal continuation'}
        $b.stage='validation'
        foreach($part in 0..7){
            $p=$states["progress$part"]
            if(!$p){continue}
            if($p.total -ne 2781 -or $p.n -lt 1 -or $p.n -gt 2781 -or $p.config.inference -ne $binding -or
               $p.config.plan -ne $balancePlan){throw 'Different balance shard'}
            $b.validated+=$p.n
        }
        if($b.validated -eq 22248){$b.stage='checking'}
    }
    $d.temporalBalance=$b
}
$componentPlan='b10db7575502c6e05f8dde3cb5f8066ae7106d85a9fa620039455ed5e6eb0d74'
$componentCmd='cd work/runs/maps-v1/cd-components 2>/dev/null || exit 0; test -s smoke.json || exit 0; sha256sum plan.json smoke.json; if flock -n run.lock true;then echo idle;else echo active;fi; if test -s status.json;then base64 -w0 status.json;printf "\n";fi'
$stateLines=@((& $Connect -Command $componentCmd) -split '\r?\n' | Where-Object {$_})
if($stateLines.Count){
    if($stateLines.Count -notin 3,4 -or $stateLines[0] -ne "$componentPlan  plan.json" -or
       $stateLines[1] -ne '2ae1caabf84597a43e359edecc1fef2e5e5ce4540a079233eda0e0b1d1c27d7a  smoke.json' -or
       $stateLines[2] -notin 'idle','active'){throw 'Changed component review'}
    $review=@{active=($stateLines[2] -eq 'active');stage='waiting';n=0;total=22248}
    if($stateLines.Count -eq 4){
        $s=ConvertFrom-MapPanelPayload $stateLines[3]
        if($s.plan -ne $componentPlan -or $s.stage -notin 'score','check' -or
           $s.total -ne 22248 -or $s.n -lt 1 -or $s.n -gt $s.total){throw 'Invalid component status'}
        $review.n=$s.n
        $review.stage=$s.stage
    }
    $d.changeComponents=$review
}
$paired=(& $Connect -Command @'
cd work/runs/maps-v1
if test -s cd-expert/plan.json; then
    sha256sum cd-expert/plan.json cd-encoding/plan.json
    find cd-encoding -maxdepth 1 -name '*.npy' -type f -printf . | wc -c
    for f in cd-encoding/checked.json cd-expert/{train,inference,progress0,progress1,progress2,progress3,scores}.json; do
        if test -s "$f"; then
            printf '%s ' "$f"
            base64 -w0 "$f"
            printf '\n'
        fi
    done
    for f in cd-encoding/index.json cd-expert/{inference,worker0,worker1,worker2,worker3}.json; do
        if test -s "$f"; then sha256sum "$f"; fi
    done
    if test -s cd-vision/plan.json; then
        sha256sum cd-vision/plan.json
        printf 'cd-vision '
        find cd-vision -maxdepth 1 -name '*.npy' -type f -printf . | wc -c
        if test -s cd-vision/checked.json; then
            sha256sum cd-vision/index.json
            printf 'cd-vision/checked.json '
            base64 -w0 cd-vision/checked.json
            printf '\n'
        fi
    fi
    if test -s cd-fusion/validation.json; then
        sha256sum cd-fusion/{plan,validation}.json
        for f in cd-fusion/{train,inference,progress0,progress1,progress2,progress3,progress4,progress5,scores}.json; do
            if test -s "$f"; then
                printf '%s ' "$f"
                base64 -w0 "$f"
                printf '\n'
            fi
        done
        for f in cd-fusion/{inference,worker0,worker1,worker2,worker3,worker4,worker5}.json; do
            if test -s "$f"; then sha256sum "$f"; fi
        done
    fi
fi
'@) -join "`n"
if($paired){
    $lines=$paired -split '\r?\n' | Where-Object { $_ }
    $plan='1170f5d5050a05fdd6abb9cae9619b28ea3d3216b5cfef2a1e765049251e5cc8'
    $cachePlan='c2c5170cba7416b5814da74c3f14ba21e1feeca8f6658f00140b69feb57ccb25'
    if($lines[0] -ne "$plan  cd-expert/plan.json" -or $lines[1] -ne "$cachePlan  cd-encoding/plan.json" -or
       $lines[2] -notmatch '^\d+$' -or [int]$lines[2] -gt 13200){throw 'Changed paired change plan'}
    $meta=@{}
    $hashes=@{}
    $fusionMeta=@{}
    foreach($line in ($lines|Select-Object -Skip 3)){
        if($line -cmatch '^([a-f0-9]{64})  (cd-[a-z]+/\w+\.json)$'){
            $hashes[$Matches[2]]=$Matches[1]
        } elseif($line -cmatch '^cd-vision (\d+)$'){
            $meta.visionPairs=[int]$Matches[1]
        } elseif($line -cmatch '^cd-vision/checked\.json (\S+)$'){
            $meta.visionChecked=ConvertFrom-MapPanelPayload $Matches[1]
        } elseif($line -cmatch '^cd-fusion/(\w+)\.json (\S+)$'){
            $fusionMeta[$Matches[1]]=ConvertFrom-MapPanelPayload $Matches[2]
        } elseif($line -cmatch '^cd-[a-z]+/(\w+)\.json (\S+)$'){
            $meta[$Matches[1]]=ConvertFrom-MapPanelPayload $Matches[2]
        } else {throw 'Invalid paired change snapshot'}
    }
    $cd=@{encoded=[int]$lines[2];step=0;validated=0;stage='encode'}
    if($hashes['cd-vision/plan.json']){
        $visionPlan='d5e48b0328c4556c21b038b83876e122b98b11883baeb050ac5395d175d65458'
        if($hashes['cd-vision/plan.json'] -ne $visionPlan -or $null -eq $meta.visionPairs -or
           $meta.visionPairs -gt 13200){throw 'Unexpected temporal vision cache'}
        $c=$meta.visionChecked
        if($c -and ($c.n -ne 13200 -or $meta.visionPairs -ne 13200 -or $c.plan -ne $visionPlan -or
           !$c.sha -or $c.sha -ne $hashes['cd-vision/index.json'])){throw 'Wrong temporal feature index'}
        $d.temporalVision=@{n=$meta.visionPairs;checked=[bool]$c}
    }
    if($hashes['cd-fusion/validation.json']){
        $fusionPlan='548d5b9cd9195bbafc57e253c9b0927b7dd95b98d5a95014c038cc82182f319d'
        $evalPlan='9f7d17cc155821679866ee7392d1df50e91b577acb6c4aa8fe16222ba99249f4'
        if($hashes['cd-fusion/plan.json'] -ne $fusionPlan -or $hashes['cd-fusion/validation.json'] -ne $evalPlan){
            throw 'Unexpected temporal fusion setup'
        }
        $u=@{stage='waiting';step=0;validated=0}
        if($fusionMeta.train){
            $t=$fusionMeta.train
            if(!$meta.visionChecked -or !$meta.checked -or $t.plan -ne $fusionPlan -or $t.total -ne 13200 -or
               $t.n -lt 1 -or $t.n -gt 13200 -or $t.vision -ne $meta.visionChecked.sha -or $t.vae -ne $meta.checked.sha){
                throw 'Unexpected fusion training state'
            }
            $u.stage='train'
            $u.step=$t.n
        }
        if($fusionMeta.inference){
            $frozen=$hashes['cd-fusion/inference.json']
            $v=$fusionMeta.inference
            if(!$frozen -or $u.step -ne 13200 -or $v.plan -ne $fusionPlan -or $v.epoch -ne 8 -or
               $v.vision -ne $meta.visionChecked.sha -or $v.vae -ne $meta.checked.sha){throw 'Unverified fusion weights'}
            $u.stage='validation'
            foreach($i in 0..5){
                $sh=$fusionMeta["progress$i"]
                if(!$sh){continue}
                if($sh.validation -ne $evalPlan -or $sh.inference -ne $frozen -or $sh.total -ne 3708 -or
                   $sh.n -lt 1 -or $sh.n -gt 3708){throw 'Invalid fusion validation shard'}
                $u.validated+=$sh.n
            }
            if($fusionMeta.scores){
                $s=$fusionMeta.scores
                if($s.inference -ne $frozen -or $s.validation -ne $evalPlan -or $s.n -ne 22248 -or $s.train -ne $d.train -or
                   $s.val -ne $d.scaleChange.val -or $s.shards.Count -ne 6 -or $u.validated -ne 22248 -or
                   !$s.rows.qwen -or !$s.rows.joint -or !$s.rows.match){throw 'Wrong full temporal evaluation'}
                foreach($i in 0..5){
                    if($s.shards[$i] -ne $hashes["cd-fusion/worker$i.json"]){throw 'Changed temporal shard'}
                }
                $u.stage='complete'
            }
        }
        $d.temporalFusion=$u
    }
    if($meta.checked){
        if($meta.checked.n -ne 13200 -or $cd.encoded -ne 13200 -or $meta.checked.plan -ne $cachePlan -or
           $meta.checked.sha -ne $hashes['cd-encoding/index.json']){throw 'Unverified training features'}
        $cd.stage='ready'
    }
    if($meta.train){
        if(!$meta.checked -or $meta.train.plan -ne $plan -or $meta.train.index -ne $meta.checked.sha -or
           $meta.train.total -ne 13200 -or $meta.train.n -lt 1 -or $meta.train.n -gt 13200){throw 'Invalid training progress'}
        $cd.step=$meta.train.n
        $cd.stage='train'
    }
    if($meta.inference){
        $inference=$hashes['cd-expert/inference.json']
        if($cd.step -ne 13200 -or $meta.inference.epoch -ne 8 -or $meta.inference.plan -ne $plan -or
           $meta.inference.index -ne $meta.checked.sha -or !$inference){throw 'Unexpected change weights'}
        $cd.stage='validation'
        foreach($part in 0..3){
            $p=$meta["progress$part"]
            if(!$p){continue}
            if($p.inference -ne $inference -or $p.n -lt 1 -or $p.n -gt 5562){throw 'Invalid change shard'}
            $cd.validated+=$p.n
        }
        if($meta.scores){
            $s=$meta.scores
            if($cd.validated -ne 22248 -or $s.n -ne 22248 -or $s.inference -ne $inference -or
               $s.train -ne $d.train -or $s.val -ne '1f3f64b8d8269c786d6bc650acb1314b254dc8b26ff40ddd1b28e7fe659ade83' -or
               $s.plan -ne $plan -or !$s.rows.rgb -or !$s.rows.rgb_vae -or $s.shards.Count -ne 4){throw 'Incomplete change scores'}
            foreach($part in 0..3){
                if($s.shards[$part] -ne $hashes["cd-expert/worker$part.json"]){throw 'Changed validation shard'}
            }
            $cd.stage='complete'
            $cd.rows=$s.rows
        }
    }
    $d.changeExpert=$cd
}
$visibilityPath=Join-Path $PSScriptRoot '../docs/CHANGE_VISIBILITY.json'
if($d.strata -and (Test-Path -LiteralPath $visibilityPath)){
    $body=[IO.File]::ReadAllText($visibilityPath).Replace("`r`n","`n")
    $digest=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($body)))
    $v=$body|ConvertFrom-Json -AsHashtable
    if($digest -ne 'd1a637fe009d6efe5d64aa71e765fc0de0fd70a5b0233ceedfd8f7ebde8e421b' -or
       $v.config.train -ne $d.train -or $v.config.models -ne 31 -or $v.config.window -ne 9 -or
       $v.config.val -ne '1f3f64b8d8269c786d6bc650acb1314b254dc8b26ff40ddd1b28e7fe659ade83' -or
       $v.config.reference -ne 'bdd08692842c24fc7f823f3d00355a9d1f15cd4ee5d6306dcef153fdffa91247'){
        throw 'Changed small-change diagnostic'
    }
    $d.visibility=$v
    $recoverPath=Join-Path $PSScriptRoot '../docs/CHANGE_RECOVERY_B.json'
    if(Test-Path -LiteralPath $recoverPath){
        $json=[IO.File]::ReadAllText($recoverPath).Replace("`r`n","`n")
        $sha=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($json)))
        $report=$json|ConvertFrom-Json -AsHashtable
        if($sha -ne '7ce1846d5a3740c43bf1a5aab75a3576222323730772aa6457b12b62284de33c' -or
           $report.contrast -ne $digest -or $report.val -ne $v.config.val -or $report.reference -ne $v.config.reference -or
           $report.job -ne 'batch_b' -or $report.n -ne 22248 -or $report.rows.tiles.weight -ne $d.strata.tiles.weight){
            throw 'Different recovery study'
        }
        foreach($name in 'tiles','tiles77','semantic77','transport77'){
            $check=$report.rows[$name]
            $hard=$check.common.common
            if($check.small_miss -ne (875+$check.lost-$check.gained) -or $hard.n -ne 707 -or
               ($hard.hit+$hard.blank+$hard.disjoint) -ne $hard.n -or $hard.reached -gt $hard.hit){
                throw 'Invalid recovery counts'
            }
        }
        $d.recovery=$report.rows
    }
}
$geometryFile=Join-Path $PSScriptRoot '../docs/MAP_GEOMETRY.json'
$edgeFile=Join-Path $PSScriptRoot '../docs/MAP_EDGE_VOTE.json'
if($d.alignedAudit -and $d.flux.gallery -and (Test-Path -LiteralPath $geometryFile) -and (Test-Path -LiteralPath $edgeFile)){
    $before=[IO.File]::ReadAllText($geometryFile).Replace("`r`n","`n")
    $after=[IO.File]::ReadAllText($edgeFile).Replace("`r`n","`n")
    $gsha=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($before)))
    $esha=[Convert]::ToHexString([Security.Cryptography.SHA256]::HashData([Text.Encoding]::UTF8.GetBytes($after)))
    $geo=$before|ConvertFrom-Json -AsHashtable
    $edge=$after|ConvertFrom-Json -AsHashtable
    if($gsha -ne '395d992309273d608efd9f64b5751adba543ce40f6d6d4bb11f13d231fd128dc' -or
       $esha -ne '84e88366511633f6de50543574950d81f836ad554c2b6b707953d37fdb51c345' -or
       $edge.diagnostic -ne $gsha -or $geo.gallery -ne $d.flux.gallery -or $geo.aligned -ne $d.aligned.scores -or
       $geo.val -ne $d.aligned.val -or $edge.val -ne $geo.val -or $geo.n -ne 10 -or $edge.n -ne 10 -or
       $edge.rows.base.wrong -ne $geo.rows.rgb_vae.wrong){throw 'Mismatched map geometry diagnostic'}
    $d.geometry=$geo
    $d.edgeVote=$edge
}
$verifiedJobs=Join-Path $PSScriptRoot '../docs/TRANSFER_AUDITS'
if($d.scaleChange -and (Test-Path -LiteralPath $verifiedJobs)){
    $hashes=@{}
    $jobFiles=(& $Connect -Command 'cd work/runs/maps-v1/transfer-audit && sha256sum -- *.json') -join "`n"
    foreach($line in $jobFiles -split '\r?\n'){
        if($line -cmatch '^([0-9a-f]{64})  ([pq]_[a-z_]+(?:-agreement)?)\.json$'){
            $hashes[$Matches[2]]=$Matches[1]
        }
    }
    $d.transfers=@{}
    $limits='any_empty','medium_empty','large_empty','empty_fp','small_fp','fp'
    foreach($name in $d.settings.Keys){
        $record=Join-Path $verifiedJobs "$name.json"
        if(!(Test-Path -LiteralPath $record)){continue}
        $base=$d.settings[$name][0]
        $auditJob=[IO.File]::ReadAllText($record)|ConvertFrom-Json -AsHashtable
        if((Get-FileHash -LiteralPath $record).Hash -ne $hashes[$name] -or $auditJob.job -ne $name -or
           $auditJob.base -ne $base -or $auditJob.train -ne $d.train -or $auditJob.groups -ne 79 -or
           $auditJob.sat -ne $d.scaleSegment.val -or $auditJob.cd -ne $d.scaleChange.val -or
           $auditJob.steps -ne 6792 -or $auditJob.plan -ne 'cac6deeb1c9cfdca8ccf7cc22ef8115c5789957099ad2318154724ffbdf0a367' -or
           $auditJob.ref_seg -ne (Get-FileHash -LiteralPath $expandedPath).Hash -or $auditJob.ref_change -ne $scaleHash){
            throw "Different transfer evidence for $name"
        }
        foreach($model in $base,$name){
            $v=$auditJob.rows[$model]
            $live=$d.joint[$model]
            if($live.state -ne 'complete' -or $live.sha256 -ne $v.weights -or $live.det -ne $v.detector.f1 -or
               $v.detector.n -ne 2784 -or $v.detector.tp+$v.detector.fn -ne 3736 -or
               $v.satellite.n -ne 1000 -or $v.satellite_alt.n -ne 1000 -or $v.change.areas.small.n -ne 3964 -or
               $v.change.areas.tiny.n -ne 803 -or $v.change.areas.large.n -ne 5681 -or
               [math]::Abs($live.seven[0]-$v.satellite.seven[0]) -gt 1e-10 -or
               [math]::Abs($live.seven[1]-$v.satellite.seven[1]) -gt 1e-10){throw "Incomplete transfer $model"}
            foreach($field in $limits+@('small','cd','small_miss','tiny_miss')){
                if($v.change[$field] -ne $live[$field]){throw "Different transfer score $model $field"}
            }
        }
        $before=$auditJob.rows[$base].change
        $current=$auditJob.rows[$name].change
        $diff=$auditJob.effects.change
        if($current.small_miss -ne $before.small_miss+$diff.transition.loss[0]-$diff.transition.gain[0] -or
           $current.any_empty -ne $before.any_empty+$diff.empty.added-$diff.empty.removed){
            throw 'Incorrect transfer pair accounting'
        }
        foreach($field in $limits){
            if($current[$field]-$before[$field] -ne $diff.fp_delta[$field]){throw 'Wrong FP delta'}
        }
        $d.transfers[$name]=$auditJob
        $agreement=Join-Path $verifiedJobs "$name-agreement.json"
        if(!(Test-Path -LiteralPath $agreement)){continue}
        $trial=[IO.File]::ReadAllText($agreement)|ConvertFrom-Json -AsHashtable
        if((Get-FileHash -LiteralPath $agreement).Hash -ne $hashes["$name-agreement"] -or
           $trial.job -ne $name -or $trial.base -ne $base -or $trial.val -ne $auditJob.cd -or
           $trial.transfer -ne $hashes[$name] -or $trial.n -ne 22248 -or $trial.rows.Count -ne 4 -or
           $trial.screen -ne '93e284e951782a6b48cd7273d7e8eb72c3fe098a8c12bd11130557bb46b6abce'){
            throw "Different change review for $name"
        }
        foreach($policy in 'confirm','smaller','both','all_sizes'){
            $row=$trial.rows[$policy]
            if(!$row -or $row.change.areas.small.n -ne 3964 -or $row.n_expert -lt $row.cleared -or
               $row.n_expert -gt $trial.n -or $row.change.small_miss -ne
               $current.small_miss+$row.from_qwen.transition.loss[0]-$row.from_qwen.transition.gain[0]){
                throw "Incorrect change review $name $policy"
            }
            foreach($field in $limits){
                if($row.change[$field]-$before[$field] -ne $row.from_base.fp_delta[$field] -or
                   $row.change[$field]-$current[$field] -ne $row.from_qwen.fp_delta[$field]){
                    throw "Wrong reviewed FP delta $name $policy $field"
                }
            }
        }
        $d.transfers[$name].agreement=$trial.rows
    }
    # An additional comparison isolates the effect of a teacher, weight or LR.
    $controlFiles=Get-ChildItem -LiteralPath $verifiedJobs -Filter '*-controls.json' -File
    if($controlFiles){
        $remoteControls=(& $Connect -Command 'cd work/runs/maps-v1/transfer-controls && sha256sum -- *.json') -join "`n"
        $trainingSupport=Join-Path $PSScriptRoot '../docs/CHANGE_TEACHER_SUPPORT.json'
        $teacherAudit=[IO.File]::ReadAllText($trainingSupport)|ConvertFrom-Json -AsHashtable
        if((Get-FileHash -LiteralPath $trainingSupport).Hash -ne '935422b5416570cfad65673a7c2f1199ad8e235733be92cfc857d9f738f1ae67' -or
           $teacherAudit.train -ne $d.train -or $teacherAudit.n -ne 13200 -or
           $teacherAudit.rows.tiny.n+$teacherAudit.rows.mid.n -ne $teacherAudit.rows.small.n -or
           $teacherAudit.rows.empty.n+$teacherAudit.rows.small.n+$teacherAudit.rows.large.n -ne $teacherAudit.n){
            throw 'Wrong training teacher population'
        }
        $d.changeSupport=$teacherAudit.rows
        $d.transferControls=@{}
        foreach($file in $controlFiles){
            $job=$file.BaseName -replace '-controls$',''
            $report=[IO.File]::ReadAllText($file.FullName)|ConvertFrom-Json -AsHashtable
            $sha=(Get-FileHash -LiteralPath $file.FullName).Hash.ToLower()
            if(!$d.transfers[$job] -or ($remoteControls -split '\r?\n') -cnotcontains "$sha  $job.json" -or
               $report.job -ne $job -or $report.train -ne $d.train -or $report.steps -ne 6792 -or
               $report.n -ne 22248 -or $report.groups -ne 79 -or $report.sat -ne $d.scaleSegment.val -or
               $report.cd -ne $d.scaleChange.val -or $report.code -ne '6a87bf3d128caff0cf0c32757111c63ee8f664c3856ecc274e0faf838a3bffc7' -or
               $report.sources[$job] -ne $hashes[$job] -or !$report.controls.Count){
                throw "Unmatched training controls for $job"
            }
            $b=$d.transfers[$job].rows[$job]
            foreach($source in $report.controls.Keys){
                $row=$report.controls[$source]
                $a=$d.transfers[$source].rows[$source]
                $effect=$row.effects
                $loc=$row.localization
                if(!$a -or $d.transfers[$source].base -ne $d.transfers[$job].base -or
                   $report.sources[$source] -ne $hashes[$source] -or
                   $row.field -notin 'mode','weight','vision_lr' -or
                   [math]::Abs($effect.satellite.macro[0]-100*($b.satellite.seven[0]-$a.satellite.seven[0])) -gt 1e-9 -or
                   [math]::Abs($effect.satellite.edge[0]-100*($b.satellite.seven[1]-$a.satellite.seven[1])) -gt 1e-9 -or
                   [math]::Abs($effect.change.small[0]-100*($b.change.small-$a.change.small)) -gt 1e-9 -or
                   [math]::Abs($effect.change.all[0]-100*($b.change.cd-$a.change.cd)) -gt 1e-9 -or
                   [math]::Abs($effect.detector-100*($b.detector.f1-$a.detector.f1)) -gt 1e-9 -or
                   $loc.matrix.Count -ne 4 -or $b.change.areas.small.half-$a.change.areas.small.half -ne $loc.gained_half-$loc.lost_half -or
                   $b.change.small_miss-$a.change.small_miss -ne $effect.change.transition.loss[0]-$effect.change.transition.gain[0]){
                    throw "Invalid paired comparison $job with $source"
                }
                foreach($field in $limits){
                    if($effect.change.fp_delta[$field] -ne $b.change[$field]-$a.change[$field]){
                        throw "Unmatched false positives in $job"
                    }
                }
            }
            $d.transferControls[$job]=$report.controls
        }
    }
    $autoPath=Join-Path $PSScriptRoot '../docs/AUTO_EXPERTS_AUDIT.json'
    if($d.samCodeCheck -and (Test-Path -LiteralPath $autoPath)){
        $proof=@((& $Connect -Command 'cd work/runs/maps-v1/auto-experts && sha256sum audit.json && base64 -w0 checked.json') -split '\r?\n'|Where-Object {$_})
        $autoDigest='24e7c8c77379a81ec0f897a7485501530ccbc2148739dbf1b8a79da56c49116f'
        $dispatch=[IO.File]::ReadAllText($autoPath)|ConvertFrom-Json -AsHashtable
        $inputs=$dispatch.plan
        if($proof.Count -ne 2 -or $proof[0] -ne "$autoDigest  audit.json" -or
           (ConvertFrom-MapPanelPayload $proof[1]).sha -ne $autoDigest -or
           (Get-FileHash -LiteralPath $autoPath).Hash -ne $autoDigest -or
           $inputs.train -ne $d.train -or $inputs.sat -ne $d.scaleSegment.val -or $inputs.cd -ne $d.scaleChange.val -or
           $inputs.arm -ne 'to_center_boundary' -or $inputs.policy -ne 'both' -or
           $inputs.land -ne (Get-FileHash -LiteralPath $joinedFile).Hash -or
           $dispatch.segment.unique -ne 500 -or $dispatch.segment.groups -ne 79 -or
           $dispatch.segment.n -ne 1000 -or $dispatch.segment.wordings -ne 2 -or $dispatch.rows.Count -ne 3){
            throw 'Wrong joint expert comparison'
        }
        foreach($i in 0,1){
            if($dispatch.segment.seven[$i] -ne $d.samCodeCheck.rows.to_center_boundary.seven[$i]){
                throw 'Different dispatched land scores'
            }
        }
        foreach($name in 'q_change','p_all','q_all'){
            $prior=$d.transfers[$name].rows[$name]
            $v=$dispatch.rows[$name]
            $e=$v.effects.change
            if(!$prior -or $prior.weights -ne $v.weights -or $hashes[$name] -ne $inputs.sources[$name] -or
               $prior.detector.f1 -ne $v.detector.f1 -or $prior.satellite.routed -ne 1000 -or
               $prior.satellite_alt.routed -ne 1000 -or $v.change.areas.small.n -ne 3964 -or
               $v.selected -lt $v.cleared -or $v.selected -gt 22248 -or
               $v.change.small_miss -ne $prior.change.small_miss+$e.transition.loss[0]-$e.transition.gain[0]){
                throw "Wrong frozen model in expert replay $name"
            }
            $replay=$d.transfers[$name].agreement
            if(!$replay -or $replay.both.change.cd -ne $v.change.cd -or $replay.both.change.small -ne $v.change.small -or
               $replay.both.change.small_miss -ne $v.change.small_miss -or $replay.both.n_expert -ne $v.selected -or
               $replay.confirm.n_expert+$replay.smaller.n_expert -ne $v.selected -or $replay.confirm.n_expert -ne $v.cleared -or
               $replay.confirm.from_qwen.transition.loss[0]+$replay.smaller.from_qwen.transition.loss[0] -ne $e.transition.loss[0] -or
               $replay.confirm.from_qwen.transition.gain[0]+$replay.smaller.from_qwen.transition.gain[0] -ne $e.transition.gain[0]){
                throw "Mismatch with expert policy replay $name"
            }
            $passes=$v.change.small_miss -lt 875
            foreach($f in $limits){
                if($v.change[$f] -ne $prior.change[$f]+$e.fp_delta[$f]){throw 'Wrong expert error delta'}
                $passes=$passes -and $v.change[$f] -le $d.joint.tiles[$f]
            }
            if($passes -ne $v.change.passed){throw 'Incorrect historical error constraints'}
        }
        $d.autoExperts=$dispatch
    }
}
$pairFile=Join-Path $PSScriptRoot '../docs/CHANGE_EXPERT_AUDIT.json'
if($d.changeExpert.stage -eq 'complete' -and $d.transfers.q_land -and $d.transfers.p_change.agreement -and
   $d.transfers.q_change.agreement -and (Test-Path -LiteralPath $pairFile)){
    $pair=[IO.File]::ReadAllText($pairFile)|ConvertFrom-Json -AsHashtable
    $pairHash=(Get-FileHash -LiteralPath $pairFile).Hash.ToLower()
    $evidence=@((& $Connect -Command 'cd work/runs/maps-v1 && sha256sum cd-expert/{scores,inference}.json cd-encoding/index.json cd-expert-audit/{plan,scores}.json') -split '\r?\n'|Where-Object {$_})
    if($pair.plan -ne '5ccf8c7d163e6630841393f406af475d4c16e6c61fbcf809f5c293db37007bbc' -or
       $pair.source -ne 'b83d725d8d66cee428f4dd6953ae3e0d4e14c2355df593f7222e6d6485d64ad6' -or
       $pair.n -ne 22248 -or $pair.val -ne $d.scaleChange.val -or $pair.routing.Count -ne 4 -or
       $evidence.Count -ne 5 -or $evidence[0] -ne "$($pair.source)  cd-expert/scores.json" -or
       $evidence[1] -ne "$($pair.inference)  cd-expert/inference.json" -or
       $evidence[2] -ne "$($pair.index)  cd-encoding/index.json" -or
       $evidence[3] -ne "$($pair.plan)  cd-expert-audit/plan.json" -or
       $evidence[4] -ne "$pairHash  cd-expert-audit/scores.json"){throw 'Changed paired change evidence'}
    $fields=$limits+@('cd','small','small_miss','tiny_miss')
    foreach($mode in 'rgb','rgb_vae'){
        foreach($field in $fields){
            if($pair.rows[$mode][$field] -ne $d.changeExpert.rows[$mode][$field]){throw "Different expert score $field"}
        }
    }
    $query=$d.transfers.q_land.rows.adapt_query.change
    $item=@{change=$pair.rows.rgb_vae;vs_control=$pair.paired;vs_qwen=$pair.vs_query}
    Test-ChangeComparison $item $pair.rows.rgb $query $d.joint.tiles $limits
    foreach($job in 'adapt_query','q_land','q_change','p_change'){
        $row=$pair.routing[$job]
        $before=if($job -eq 'adapt_query'){$query}else{$d.transfers[$job].rows[$job].change}
        foreach($field in $fields){
            if($row.original[$field] -ne $before[$field]){throw "Different 4B result $job $field"}
            if($job -in 'q_change','p_change' -and $row.resnet[$field] -ne $d.transfers[$job].agreement.both.change[$field]){
                throw "Changed original review $job $field"
            }
        }
        $item=@{change=$row.rgb_vae;vs_control=$row.vs_resnet;vs_qwen=$row.vs_qwen}
        Test-ChangeComparison $item $row.resnet $before $d.joint.tiles $limits
        foreach($field in 'any_empty','medium_empty','large_empty','empty_fp'){
            if($row.rgb_vae[$field] -gt $before[$field]){throw "Added empty-scene area $job $field"}
        }
        if($row.n_vae -lt 0 -or $row.n_vae -gt 22248){
            throw "Bad area selection $job"
        }
    }
    $d.changeExpert.audit=$pair
}
$temporalFile=Join-Path $PSScriptRoot '../docs/TEMPORAL_FUSION_AUDIT.json'
if($d.temporalFusion.stage -eq 'complete' -and $d.changeExpert.audit -and (Test-Path -LiteralPath $temporalFile)){
    $temporalHash=(Get-FileHash -LiteralPath $temporalFile).Hash
    $a=[IO.File]::ReadAllText($temporalFile)|ConvertFrom-Json -AsHashtable
    $cmd='cd work/runs/maps-v1/temporal-audit && test "$(wc -l < verified.sha256)" -eq 4 && sha256sum -c --status verified.sha256 && sha256sum plan.json scores.json ../cd-fusion/scores.json ../cd-fusion/inference.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($temporalHash -ne '2be46377c3a3f197b09cbccf843342ebcf26caadeba366e85232b6eacf80d077' -or
       $a.plan -ne '61fabd3da6931d00f4ea75885e79388f31a555a23acacdfba1bfeca5d21a3da8' -or
       $proof.Count -ne 4 -or $proof[0] -ne "$($a.plan)  plan.json" -or
       $proof[1] -ne "$temporalHash  scores.json" -or $proof[2] -ne "$($a.source)  ../cd-fusion/scores.json" -or
       $proof[3] -ne "$($fusionMeta.scores.inference)  ../cd-fusion/inference.json" -or
       $a.n -ne 22248 -or $a.rows.Count -ne 3 -or $a.contrasts.Count -ne 3 -or
       $a.routing.Count -ne 4 -or $a.val -ne $d.scaleChange.val){throw 'Different temporal audit'}
    $checks=$limits+@('cd','small','small_miss','tiny_miss')
    foreach($arm in 'qwen','joint','match'){
        $row=$a.rows[$arm]
        foreach($field in $checks){
            if($row[$field] -ne $fusionMeta.scores.rows[$arm][$field]){throw 'Different temporal score'}
        }
        if($row.recovery.common.n -ne 707 -or $row.recovery.previously_blank.n -ne 293 -or
           $row.recovery.previously_disjoint.n -ne 414){throw 'Different shared temporal failures'}
        $item=@{change=$row;vs_control=$row.comparisons.rgb_vae;vs_qwen=$row.comparisons.tiles}
        Test-ChangeComparison $item $d.changeExpert.audit.rows.rgb_vae $d.joint.tiles $d.joint.tiles $limits
    }
    foreach($combo in $a.contrasts.Keys){
        $end,$start=$combo -split ' - '
        $e=$a.contrasts[$combo]
        $item=@{change=$a.rows[$end];vs_control=$e;vs_qwen=$e}
        Test-ChangeComparison $item $a.rows[$start] $a.rows[$start] $d.joint.tiles $limits
    }
    foreach($job in 'adapt_query','q_land','p_change','q_change'){
        $row=$a.routing[$job]
        $ref=$d.changeExpert.audit.routing[$job]
        foreach($field in $checks){
            if($row.original[$field] -ne $ref.original[$field] -or $row.rgb_vae[$field] -ne $ref.rgb_vae[$field]){
                throw 'Changed temporal routing comparison'
            }
        }
        foreach($arm in 'qwen','joint','match'){
            $v=$row.experts[$arm]
            $item=@{change=$v.change;vs_control=$v.vs_vae;vs_qwen=$v.vs_qwen}
            Test-ChangeComparison $item $row.rgb_vae $row.original $d.joint.tiles $limits
        }
    }
    $d.temporalFusion.audit=$a
}
$selectionFile=Join-Path $PSScriptRoot '../docs/TEMPORAL_SELECTION_AUDIT.json'
if($d.temporalFusion.audit -and (Test-Path -LiteralPath $selectionFile)){
    $a=[IO.File]::ReadAllText($selectionFile)|ConvertFrom-Json -AsHashtable
    $cmd='cd work/runs/maps-v1/temporal-selection && test "$(wc -l < verified.sha256)" -eq 2 && sha256sum -c --status verified.sha256 && sha256sum plan.json audit.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    $selHash=(Get-FileHash -LiteralPath $selectionFile).Hash
    if($proof.Count -ne 2 -or $selHash -ne 'ff963a1202e65d41bc987e08a1b9dba009d6c53db72d624165ccef4e74919e5f' -or
       $a.plan -ne '448548d5de99295b1560e5f3d1feb8cdd405a614d16902a986e963c1c7f100a3' -or $a.source -ne $temporalHash -or
       $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$selHash  audit.json" -or
       $a.val -ne $d.scaleChange.val -or $a.train -ne $d.train -or $a.n -ne 22248 -or $a.rows.Count -ne 4){
        throw 'Different change routing study'
    }
    foreach($job in 'adapt_query','q_land','p_change','q_change'){
        $ctrl=$d.temporalFusion.audit.routing[$job]
        foreach($arm in 'joint','match'){
            $old=$ctrl.experts[$arm]
            $rows=$a.rows[$job][$arm]
            if($rows.Count -ne 4){throw 'Missing change decisions'}
            foreach($mode in 'large_confirmed','large_open','both_confirmed','both_open'){
                $v=$rows[$mode]
                $extra=if($mode.StartsWith('both_')){$old.n_expert}else{0}
                if($v.n_expert -ne $v.n_large+$extra -or $v.n_large -ne $rows[$mode.Replace('both_','large_')].n_large -or
                   $v.n_expert -gt 22248 -or $v.cleared -gt $v.n_expert){throw 'Wrong change decision counts'}
                Test-ChangeComparison $v $old.change $ctrl.original $d.joint.tiles $limits
            }
        }
    }
    $d.temporalSelection=$a
}
$autoFusionFile=Join-Path $PSScriptRoot '../docs/AUTO_FUSION_AUDIT.json'
if($d.autoExperts -and $d.temporalSelection -and (Test-Path -LiteralPath $autoFusionFile)){
    $a=[IO.File]::ReadAllText($autoFusionFile)|ConvertFrom-Json -AsHashtable
    $digest=(Get-FileHash -LiteralPath $autoFusionFile).Hash
    $cmd='cd work/runs/maps-v1 && sha256sum auto-fusion/{audit,checked}.json cd-fusion/epoch.pt'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($digest -ne '1f62699e91646da3f402f8b2d9ecd73bb29a17083312250b82e79299cbf68eca' -or
       $proof.Count -ne 3 -or $proof[0] -ne "$digest  auto-fusion/audit.json" -or
       $proof[1] -ne 'a5eeeaff7789b0225c8f26b0e99b14fc8e102597df4698f5c061ec9cbd167643  auto-fusion/checked.json' -or
       $proof[2] -ne "$($a.plan.temporal)  cd-fusion/epoch.pt" -or $a.plan.reference -ne $selHash -or
       $a.plan.arm -ne $d.autoExperts.plan.arm -or $a.plan.land -ne $d.autoExperts.plan.land -or
       $a.plan.decoder -ne 'joint' -or $a.plan.policy -ne 'both_open' -or $a.plan.train -ne $d.train -or
       $a.plan.sat -ne $d.aligned.val -or $a.plan.cd -ne $d.scaleChange.val -or
       $a.segment.n -ne 1000 -or $a.segment.wordings -ne 2 -or $a.segment.groups -ne 79 -or
       $a.segment.unique -ne 500 -or $a.rows.Count -ne 4){throw 'Different combined experiment'}
    foreach($i in 0,1){
        if($a.segment.seven[$i] -ne $d.autoExperts.segment.seven[$i]){throw 'Changed segmentation expert'}
    }
    foreach($job in 'q_land','q_change','q_all','p_all'){
        $v=$a.rows[$job]
        $ctrl=$d.transfers[$job].rows[$job]
        if($v.weights -ne $ctrl.weights -or $v.detector.f1 -ne $ctrl.detector.f1 -or $v.detector.n -ne 2784 -or
           $v.selected -lt $v.cleared -or $v.selected -gt 22248){throw 'Changed base model'}
        if($job -in 'q_land','q_change'){
            $prior=$d.temporalSelection.rows[$job].joint.both_open
            if($prior.n_expert -ne $v.selected -or $prior.cleared -ne $v.cleared){throw 'Different replacement count'}
            foreach($f in $checks){
                if($v.change[$f] -ne $prior.change[$f]){throw 'Mismatched paired experiments'}
            }
        }
        $check=@{change=$v.change;vs_qwen=$v.effects.change;vs_control=$v.effects.change}
        Test-ChangeComparison $check $ctrl.change $ctrl.change $d.joint.tiles $limits
    }
    $d.autoFusion=$a
}
$dualFile=Join-Path $PSScriptRoot '../docs/TEMPORAL_REVIEW_AUDIT.json'
if($d.autoFusion -and (Test-Path -LiteralPath $dualFile)){
    $digest=(Get-FileHash -LiteralPath $dualFile).Hash
    $a=[IO.File]::ReadAllText($dualFile)|ConvertFrom-Json -AsHashtable
    $cmd='cd work/runs/maps-v1/temporal-review && test "$(wc -l < verified.sha256)" -eq 2 && sha256sum -c --status verified.sha256 && sha256sum plan.json audit.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($digest -ne 'f0b98156001735537d8e42b42706700399a14e0cf64eda9e3d6d36bcb19dc2fc' -or
       $proof.Count -ne 2 -or $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$digest  audit.json" -or
       $a.plan -ne '1cadbd938cacaf12a73ba79cc2872a260f6cb08ed4c546720a3b1b4ceec95ead' -or
       $a.parent -ne (Get-FileHash -LiteralPath $autoFusionFile).Hash -or $a.train -ne $d.train -or
       $a.val -ne $d.scaleChange.val -or $a.n -ne 22248 -or $a.rows.Count -ne 12){throw 'Different review study'}
    foreach($job in $a.rows.Keys){
        $result=$a.rows[$job]
        $ctrl=$d.transfers[$job].rows[$job]
        if(!$ctrl -or $result.weights -ne $ctrl.weights -or $result.det -ne $ctrl.detector.f1 -or
           $result.modes.Count -ne 3){throw 'Unmatched frozen model'}
        $primary=$result.modes.fusion.change
        if($d.autoFusion.rows[$job]){
            foreach($f in $checks){
                if($primary[$f] -ne $d.autoFusion.rows[$job].change[$f]){throw 'Fusion reference drift'}
            }
        }
        foreach($mode in 'fusion','compact','review'){
            $v=$result.modes[$mode]
            if($v.routes.Count -ne 3 -or ($v.routes|Measure-Object -Sum).Sum -ne 22248){throw 'Bad routing counts'}
            Test-ChangeComparison $v $primary $ctrl.change $d.joint.tiles $limits
        }
    }
    $d.temporalReview=$a
}
$compactArchive=Join-Path $PSScriptRoot '../docs/AUTO_COMPACT_AUDIT.json'
if($d.temporalReview -and (Test-Path -LiteralPath $compactArchive)){
    $digest=(Get-FileHash -LiteralPath $compactArchive).Hash
    $a=[IO.File]::ReadAllText($compactArchive)|ConvertFrom-Json -AsHashtable
    $cmd='cd work/runs/maps-v1/auto-compact && sha256sum audit.json checked.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($digest -ne '0ef0bdcff0482db6461adbf85af0142f30090800f565222aab9d417777be164d' -or
       $proof.Count -ne 2 -or $proof[0] -ne "$digest  audit.json" -or
       $proof[1] -ne 'c50df2d21f324f940d34fdf0247d487cdae42ca21b18f459c3bf3a5a886d4cfc  checked.json' -or
       $a.plan.study -ne (Get-FileHash -LiteralPath $dualFile).Hash -or $a.plan.policy -ne 'compact' -or
       $a.plan.parent -ne (Get-FileHash -LiteralPath $autoFusionFile).Hash -or $a.rows.Count -ne 4 -or
       $a.segment.n -ne 1000 -or $a.segment.unique -ne 500 -or $a.segment.groups -ne 79 -or
       $a.segment.wordings -ne 2){throw 'Incorrect compact routing'}
    foreach($i in 0,1){
        if($a.segment.seven[$i] -ne $d.autoFusion.segment.seven[$i]){throw 'Different compact segmentation'}
    }
    foreach($job in 'p_all','q_all','q_change','q_land'){
        $v=$a.rows[$job]
        $r=$d.temporalReview.rows[$job]
        if($v.weights -ne $r.weights -or $v.det -ne $r.det -or
           ($v.routes -join ',') -ne ($r.modes.compact.routes -join ',')){throw 'Changed large area routing'}
        foreach($field in $checks){
            if($v.change[$field] -ne $r.modes.compact.change[$field]){throw 'Different compact metrics'}
        }
    }
    $d.autoCompact=$a
}
function Add-VisionRoutes($setting,$key,$file,$archiveHash,$planHash,$checkHash) {
    $visualArchive=Join-Path $PSScriptRoot "../docs/$file"
    if(!$d.autoCompact -or !(Test-Path -LiteralPath $visualArchive)){return}
    $sourceCount=if($setting -in 'visual_kd','visual_all'){4}else{2}
    $digest=(Get-FileHash -LiteralPath $visualArchive).Hash
    $a=[IO.File]::ReadAllText($visualArchive)|ConvertFrom-Json -AsHashtable
    $cmd='cd work/runs/maps-v1/vision-routes/SETTING && sha256sum plan.json audit.json checked.json'
    $cmd=$cmd.Replace('SETTING',$setting)
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($digest -ne $archiveHash -or
       $a.plan -ne $planHash -or
       $proof.Count -ne 3 -or $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$digest  audit.json" -or
       $proof[2] -ne "$checkHash  checked.json" -or
       $a.reference -ne (Get-FileHash -LiteralPath $compactArchive).Hash -or $a.policy -ne 'compact' -or
       $a.sat -ne $d.scaleSegment.val -or $a.val -ne $d.scaleChange.val -or $a.n -ne 22248 -or
       $a.train -ne $d.train -or $a.rows.Count -ne 4 -or $a.paired.Count -ne 2 -or $a.sources.Count -ne $sourceCount -or
       $a.segment.wordings -ne 2 -or $a.segment.groups -ne 79 -or $a.segment.n -ne 1000 -or $a.segment.unique -ne 500){
        throw 'Invalid paired vision routing'
    }
    foreach($i in 0,1){
        if($a.segment.seven[$i] -ne $d.autoCompact.segment.seven[$i]){throw 'Different routed satellite result'}
    }
    foreach($prefix in 'p_','q_'){
        $job=$prefix+$setting
        $x=$d.transfers[$job]
        $base=$x.base
        $training=$x.rows
        if($setting -in 'visual_kd','visual_all'){
            $mode=if($setting -eq 'visual_all'){'all'}else{'both'}
            $base=$prefix+$mode
            $priorJob=$d.transfers[$base]
            if($x.teacher -ne $mode -or $x.weight -ne 0.3 -or $priorJob.base -ne $x.base -or
               $x.teacher -ne $priorJob.teacher -or $x.weight -ne $priorJob.weight -or
               $priorJob.vision_lr -ne '1.5e-6' -or $d.transferControls[$job][$base].field -ne 'vision_lr' -or
               $a.sources[$base] -ne (Get-FileHash -LiteralPath (Join-Path $verifiedJobs "$base.json")).Hash){
                throw 'Wrong matched teacher or vision rate'
            }
            $training=@{}
            $training[$job]=$x.rows[$job]
            $training[$base]=$priorJob.rows[$base]
        }elseif($x.teacher -or $x.weight -ne 0){throw 'Unexpected teacher'}
        if(!$x -or $x.vision_lr -ne '5e-6' -or $a.pairs[$job] -ne $base -or
           $a.sources[$job] -ne (Get-FileHash -LiteralPath (Join-Path $verifiedJobs "$job.json")).Hash){
            throw 'Incorrect visual training comparison'
        }
        foreach($k in $base,$job){
            $s=$a.rows[$k]
            if($s.weights -ne $training[$k].weights -or $s.det -ne $training[$k].detector.f1 -or
               $s.routes.Count -ne 3 -or ($s.routes|Measure-Object -Sum).Sum -ne 22248){
                throw 'Inconsistent vision checkpoint'
            }
            $prior=$a.rows[$base].change
            if($k -eq $base){
                $prior=$training[$k].change
                $s=@{change=$s.change;vs_control=$s.vs_qwen;vs_qwen=$s.vs_qwen}
            }
            Test-ChangeComparison $s $prior $training[$k].change $d.joint.tiles $limits
        }
        foreach($variant in 'single','compact'){
            $r=if($variant -eq 'single'){$training}else{$a.rows}
            $m=$a.paired[$job][$variant]
            $t=0
            foreach($i in 0..3){
                $row=($m.matrix[$i]|Measure-Object -Sum).Sum
                $col=0
                foreach($j in 0..3){$col+=$m.matrix[$j][$i]}
                $t+=$row
                if(($i -eq 0 -and ($row -ne $r[$base].change.small_miss -or $col -ne $r[$job].change.small_miss)) -or
                   ($i -eq 3 -and ($row -ne $r[$base].change.areas.small.half -or $col -ne $r[$job].change.areas.small.half -or
                    $m.gained_half -ne $col-$m.matrix[3][3] -or $m.lost_half -ne $row-$m.matrix[3][3]))){
                    throw 'Different vision localization transition'
                }
            }
            if($t -ne 3964){throw 'Changed small-change population'}
        }
    }
    $d[$key]=$a
}
Add-VisionRoutes 'vision' 'visionRoutes' 'VISION_ROUTES_AUDIT.json' `
    '633f9b5f2b55b2861b38e625957ac8e4d674ee5c8fbfaf5e7ecd08bb05227583' `
    'cda8128913a71eb6bc5fbe287360d6f98353a99851573ff45c445c75769bc9ad' `
    'c09e5f8c3b5a8b0700ba178346bd5a6afb13276c33430d364dd4fa606e252f18'
Add-VisionRoutes 'visual_kd' 'visionKD' 'VISION_KD_ROUTES_AUDIT.json' `
    'fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59' `
    '8db20716201a6aa50a8a59ed74300e4d66aa92ada1a80a2ef9319e1f048f2f3a' `
    'e06852ef24e7dcb5895935ac69384494b7d8d738577ef3c027ee6afa5b0acec0'
Add-VisionRoutes 'visual_all' 'visionAll' 'VISION_ALL_ROUTES_AUDIT.json' '43c08266f19e42983f436a6f7dd7fd3cc1074a911be9e97cc3908cae894d2aff' 'cbd45c7095d1262bf532ac07c2ce5d16b55ee75fb4f921c6a6dbd9419d35b4b7' '5fcc7e078d059e4ee58d242ee9c6857431acf9235b681293aeb2ad9e0c90ac26'
function Add-WeightStudy($setting,$key,$mode,$file,$control,$weight,$digest,$planHash,$proofHash){
    $weightFile=Join-Path $PSScriptRoot "../docs/$file"
    if(!$d.visionKD -or !$control -or !(Test-Path -LiteralPath $weightFile)){return}
    if($setting -notin 'light','edge_kd'){throw 'Invalid weight comparison'}
    $a=[IO.File]::ReadAllText($weightFile)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $weightFile).Hash
    $cmd='cd work/runs/maps-v1/weight-routes/SETTING && sha256sum plan.json audit.json checked.json'
    $cmd=$cmd.Replace('SETTING',$setting)
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($sha -ne $digest -or
       $a.plan -ne $planHash -or
       $a.setting -ne $setting -or $a.policy -ne 'compact' -or $a.reference -ne $d.visionKD.reference -or
       $a.train -ne $d.train -or $a.val -ne $d.scaleChange.val -or $a.sat -ne $d.scaleSegment.val -or
       $a.n -ne 22248 -or $a.repeats -ne 2000 -or $a.seed -ne 42 -or $a.rows.Count -ne 4 -or
       $a.segment.n -ne 1000 -or $a.segment.groups -ne 79 -or $a.segment.wordings -ne 2 -or
       $proof.Count -ne 3 -or $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$sha  audit.json" -or
       $proof[2] -ne "$proofHash  checked.json"){
        throw 'Wrong weight comparison'
    }
    foreach($i in 0,1){
        if($a.segment.seven[$i] -ne $d.visionKD.segment.seven[$i]){throw 'Different map expert'}
    }
    foreach($prefix in 'p_','q_'){
        $job=$prefix+$setting
        $other=$prefix+$mode
        $prior=$control.rows[$other]
        if($a.pairs[$job] -ne $other -or $d.transferControls[$job][$other].field -ne 'weight' -or
           $a.controls[$job] -ne (Get-FileHash -LiteralPath (Join-Path $verifiedJobs "$job-controls.json")).Hash -or
           $d.transfers[$other].weight -ne 0.3 -or $d.transfers[$job].weight -ne $weight){
            throw 'Wrong teacher weight'
        }
        foreach($k in $job,$other){
            $v=$a.rows[$k]
            $r=$d.transfers[$k].rows[$k]
            if($a.sources[$k] -ne $hashes[$k] -or $v.weights -ne $r.weights -or $v.det -ne $r.detector.f1 -or
               $d.transfers[$k].teacher -ne $mode -or $d.transfers[$k].vision_lr -ne '1.5e-6' -or
               $v.routes.Count -ne 3 -or ($v.routes|Measure-Object -Sum).Sum -ne 22248){
                throw 'Unmatched joint dispatch'
            }
        }
        foreach($field in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
            if($a.rows[$other].change[$field] -ne $prior.change[$field]){throw 'Different compact reference'}
        }
        Test-ChangeComparison $a.rows[$job] $prior.change $d.transfers[$job].rows[$job].change $d.joint.tiles $limits
        foreach($type in 'single','compact'){
            $loc=$a.paired[$job][$type]
            $left=if($type -eq 'single'){$d.transfers[$other].rows[$other].change}else{$prior.change}
            $right=if($type -eq 'single'){$d.transfers[$job].rows[$job].change}else{$a.rows[$job].change}
            if($loc.matrix.Count -ne 4 -or $loc.gained_half-$loc.lost_half -ne $right.areas.small.half-$left.areas.small.half){
                throw 'Incorrect localization effects'
            }
        }
    }
    $d[$key]=$a
}
$weightFile=Join-Path $PSScriptRoot '../docs/WEIGHT_ROUTES_LIGHT_AUDIT.json'
Add-WeightStudy 'light' 'weightLight' 'both' 'WEIGHT_ROUTES_LIGHT_AUDIT.json' $d.visionKD 0.10 `
    '5a1dda9ae6b6c97121ad12e2586ac33fbf04e67c6d34a0b31f12246691423434' 'f49577b93d214f80fc1a8e8fa7815de4d7bd41606e5ebe346ecc2925072a359a' 'fb1e92d2af3d88a6374907f368e7caefbda0d4a8653b07b955fa13868f797033'
Add-WeightStudy 'edge_kd' 'weightEdge' 'all' 'WEIGHT_ROUTES_EDGE_KD_AUDIT.json' $d.autoCompact 0.80 `
    'd2c602d5ed4301dfbe8b0dd612e23634a91b5a16da7574d54b31dc1219a9de3d' 'a619bbddeefc9a53b363e996d4a55639fec7cc7c1dcd9512695a7a57233ba58f' 'ab848fe63b05abe17aaa6b36b3f5702881cc36a2cf6aae7cd4524e91b65527d6'
$limitFile=Join-Path $PSScriptRoot '../docs/MASK_LIMITS_AUDIT.json'
if($d.weightLight -and $d.landOverlap.audit -and (Test-Path -LiteralPath $limitFile)){
    $a=[IO.File]::ReadAllText($limitFile)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $limitFile).Hash
    $cmd='cd work/runs/maps-v1/mask-limits && sha256sum plan.json audit.json checked.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    $land=$a.land
    if($sha -ne '8cc163116ac81e38b6599bfec5e0448b70905ca73ac36a15b6d3db5cb8404fbd' -or
       $a.plan -ne 'bdcdbd65f2f8dfdfb3cfc96022232206d444c4463e9e84aea09515695d094591' -or
       !$a.diagnostic -or $land.rows.Count -ne 10 -or $land.arms.Count -ne 15 -or
       $land.baseline -ne $d.weightLight.segment.seven[0] -or
       $a.dispatch['weight-routes/light'] -ne (Get-FileHash -LiteralPath $weightFile).Hash -or
       $a.train -ne $d.train -or $a.val -ne $d.scaleSegment.val -or $a.cd -ne $d.scaleChange.val -or
       $a.change.n -ne 22248 -or $a.change.rows.Count -ne 6 -or
       $proof.Count -ne 3 -or $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$sha  audit.json" -or
       $proof[2] -ne 'cf83c0a04e28dbec25764994e5ed478a1e237ab527d9dcb3ead9328499707f29  checked.json'){
        throw 'Unverified mask bounds'
    }
    foreach($key in $a.models.Keys){
        $file=Join-Path $PSScriptRoot ("../docs/"+$key.ToUpperInvariant().Replace('-','_')+"_AUDIT.json")
        if($a.models[$key].audit -ne (Get-FileHash -LiteralPath $file).Hash){throw 'Different input model'}
    }
    $means=@{base=0.0;generated=0.0;all=0.0;blank=0.0;pixel=0.0}
    foreach($i in 1..10){
        $label=$d.landOverlap.audit.labels[$i]
        $r=$land.rows[$label]
        $t=$d.landOverlap.audit.rows.line_pair.counts[$label]
        if($r.gold -ne $t.tp+$t.fn -or $r.shared_fp -gt $t.fp -or $r.shared_fn -gt $t.fn -or
           $r.base.mask -gt $r.generated.mask -or $r.generated.mask -gt $r.all.mask -or $r.all.mask -gt $r.pixel -or
           $r.all.mask -gt $r.all.with_empty -or $r.pixel -ne ($r.gold-$r.shared_fn)/($r.gold+$r.shared_fp)){
            throw 'Wrong land oracle'
        }
        if($i -le 7){
            foreach($k in 'base','generated','all'){$means[$k]+=$r[$k].mask/7}
            $means.blank+=$r.all.with_empty/7
            $means.pixel+=$r.pixel/7
        }
    }
    foreach($k in $means.Keys){
        $v=if($k -in 'blank','pixel'){$land[$k]}else{$land.seven[$k]}
        if([math]::Abs($means[$k]-$v) -gt 1e-10){throw 'Mismatched oracle mean'}
    }
    foreach($k in $a.change.rows.Keys){
        $v=$a.change.rows[$k]
        $r=if($d.weightLight.rows[$k]){$d.weightLight.rows[$k].change}else{$d.visionKD.rows[$k].change}
        if($hashes[$k] -ne $a.sources[$k] -or $r.cd -ne $v.cd -or $r.small -ne $v.small_iou -or
           $r.small_miss -ne $v.miss -or $v.cd -gt $v.all.mask -or $v.small_iou -gt $v.small.mask -or
           $v.small.common_misses -gt $v.miss -or $v.small.can_half -lt $r.areas.small.half){
            throw 'Wrong change oracle control'
        }
        foreach($slice in 'all','small'){
            $pool=$a.change.pool[$slice]
            if($v[$slice].best -gt $v[$slice].mask -or $v[$slice].mask -gt $v[$slice].with_empty -or
               $pool.mask -lt $v[$slice].mask -or $pool.mask -gt $pool.with_empty -or $pool.with_empty -gt 1){
                throw 'Wrong change oracle bound'
            }
        }
    }
    $d.maskLimits=$a
}
$consensusFile=Join-Path $PSScriptRoot '../docs/LAND_CONSENSUS_AUDIT.json'
if($d.maskLimits -and (Test-Path -LiteralPath $consensusFile)){
    $a=[IO.File]::ReadAllText($consensusFile)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $consensusFile).Hash
    $cmd='cd work/runs/maps-v1/land-consensus && sha256sum plan.json audit.json checked.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($sha -ne 'e97c6acd5bd688e278a26150755330b8f52a21e81cdfa6ed17c809150926e727' -or $a.plan -ne '40a52a66107be23d1302b84b326d7932e39471ae1163211d05a2521bf94ad387' -or
       $a.baseline -ne (Get-FileHash -LiteralPath $limitFile).Hash -or !$a.diagnostic -or
       $a.n -ne 1000 -or $a.unique -ne 500 -or $a.groups -ne 79 -or $a.rows.Count -ne 10 -or
       $a.train -ne $d.train -or $a.val -ne $d.scaleSegment.val -or
       ($a.labels -join '|') -ne ($d.landOverlap.audit.labels -join '|') -or
       ($a.arms -join '|') -ne ($d.maskLimits.land.arms -join '|') -or
       $proof.Count -ne 3 -or $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$sha  audit.json" -or
       $proof[2] -ne '12a7f44d7732467fc166a00727b249129f49a4eb78e34d5eff450c3df69e923b  checked.json'){
        throw 'Unverified shared errors'
    }
    foreach($i in 1..10){
        $r=$a.rows[$a.labels[$i]]
        $ref=$d.maskLimits.land.rows[$a.labels[$i]]
        if($r.gold -ne $ref.gold -or ($r.fn|Measure-Object -Sum).Sum -ne $ref.shared_fn -or
           ($r.fp|Measure-Object -Sum).Sum -ne $ref.shared_fp){throw 'Changed shared errors'}
        foreach($j in 0..3){
            if(($r.missed_as[$j]|Measure-Object -Sum).Sum -ne $r.fn[$j] -or
               ($r.false_from[$j]|Measure-Object -Sum).Sum -ne $r.fp[$j] -or
               $r.missed_as[$j][$i] -ne 0 -or $r.false_from[$j][$i] -ne 0){throw 'Wrong confusion counts'}
            foreach($z in 0..10){
                if($r.unanimous_as[$j][$z] -gt $r.missed_as[$j][$z]){throw 'Wrong agreement counts'}
            }
        }
    }
    $d.landConsensus=$a
}
function Read-CheckedStudy([string]$Folder,[string]$Name,[string]$Hash,[string]$Seal,[int]$Lines){
    if($Folder -notin 'cd-balance','cd-components','cd-size','cd-presence','cd-geometry','cd-regimes','cd-consensus','map-anchors','land-recovery/reader','land-recovery/paths'){throw 'Unexpected study'}
    $file=Join-Path $PSScriptRoot "../docs/$($Name)_AUDIT.json"
    if(!(Test-Path -LiteralPath $file)){return}
    if($Hash -ne (Get-FileHash -LiteralPath $file).Hash){throw "Changed archive $Folder"}
    $cmd="cd work/runs/maps-v1/$Folder && "
    $a=[IO.File]::ReadAllText($file)|ConvertFrom-Json -AsHashtable
    if($Lines){
        $proof=@((& $Connect -Command ($cmd+'sha256sum --check --status verified.sha256 && sha256sum audit.json verified.sha256 && wc -l < verified.sha256')) -split '\r?\n'|Where-Object {$_})
        if($proof.Count -ne 3 -or $proof[0] -ne "$Hash  audit.json" -or $proof[1] -ne "$Seal  verified.sha256" -or
           [int]$proof[2] -ne $Lines){throw "Unverified files $Folder"}
    }else{
        $proof=@((& $Connect -Command ($cmd+'sha256sum plan.json audit.json checked.json')) -split '\r?\n'|Where-Object {$_})
        if($proof.Count -ne 3 -or $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$Hash  audit.json" -or
           $proof[2] -ne "$Seal  checked.json"){throw "Unverified replay $Folder"}
    }
    if($a.train -ne $d.train){throw 'Changed training split'}
    return $a
}
$balHash='19005c85262558fa590a6e71865531f4c2d2d7d5dae5993d7f6375fe511e7a07'
$compHash='6fbb0d77ecc0470950dba125043cf144f157f429925fc6dacad3516d25f653b3'
$balance=Read-CheckedStudy 'cd-balance' 'TEMPORAL_BALANCE' $balHash 'af0e4f9b6061e489b8ef2c41f0679e964254474cb5ee2708f7356e960e8624b3' 13
$parts=Read-CheckedStudy 'cd-components' 'CHANGE_COMPONENTS' $compHash '534284ce4c9e0f332c34f9269b9c6df132a4254d6fc32189d2ca386ec3d829b8' 3
if($balance -and $d.temporalBalance -and $d.autoFusion){
    if($balance.config.plan -ne $balancePlan -or $balance.config.inference -ne 'da92d8fb380118fb342e8a1c95b8aded5379593a0aefb744268b2901f17de330' -or
       $d.temporalBalance.validated -ne 22248 -or $balance.n -ne 22248 -or $balance.anchor_differences -ne 0 -or
       $balance.val -ne $d.scaleChange.val -or $balance.rows.Count -ne 5 -or $balance.shards.Count -ne 8){throw 'Changed temporal anchor'}
    foreach($field in $limits+@('cd','small','small_miss','tiny_miss')){
        if($balance.qwen[$field] -ne $d.transfers.q_land.rows.q_land.change[$field] -or
           $balance.reference[$field] -ne $d.autoFusion.rows.q_land.change[$field] -or
           $balance.rows.joint.policy.both_open.change[$field] -ne $balance.reference[$field]){throw 'Wrong temporal control'}
    }
    foreach($arm in $balance.rows.Values){
        foreach($item in $arm.policy.Values){
            $pair=@{change=$item.change;vs_control=$item.vs_system;vs_qwen=$item.vs_qwen}
            Test-ChangeComparison $pair $balance.reference $balance.qwen $d.joint.tiles $limits
        }
    }
    $d.temporalBalance.audit=$balance
}
if($parts -and $d.temporalBalance.audit -and $d.changeComponents -and $d.visionRoutes){
    if($parts.parent -ne $balHash -or $parts.plan -ne $componentPlan -or $parts.val -ne $balance.val -or
       $parts.n -ne 22248 -or $parts.rows.Count -ne 2 -or $d.changeComponents.n -ne 22248 -or
       $d.changeComponents.stage -ne 'check'){throw 'Different region evaluation'}
    foreach($i in 0..1){
        if($parts.segment.seven[$i] -ne $d.visionRoutes.segment.seven[$i]){throw 'Different segmentation'}
    }
    foreach($job in 'q_vision','p_all'){
        $src=if($job -eq 'q_vision'){$d.visionRoutes.rows[$job]}else{$d.autoCompact.rows[$job]}
        $r=$parts.rows[$job]
        if($r.weights -ne $src.weights -or $r.det -ne $src.det -or $r.modes.Count -ne 6){throw 'Different component model'}
        foreach($field in $limits+@('cd','small','small_miss','tiny_miss')){
            if($r.baseline[$field] -ne $src.change[$field]){throw 'Changed compact decision'}
            foreach($k in 'control','equal'){
                if($parts.independent[$k].change[$field] -ne $balance.rows[$k].change[$field]){throw 'Wrong component input'}
            }
        }
        foreach($item in $r.modes.Values){
            Test-ChangeComparison $item $r.baseline $d.transfers[$job].rows[$job].change $d.joint.tiles $limits
        }
    }
    $d.changeComponents.audit=$parts
}
$sizeAudit=Read-CheckedStudy 'cd-size' 'CHANGE_SIZE' '37abbf22842769714c674dd098858d82e00195351caaf78fe74ae6dd25d0c04d' '0743ecf2c87ea74a0d0dcf239572d5717c2d786c27360bb33bc2ce31bb7b1de3' 0
if($sizeAudit -and $d.changeComponents.audit -and $d.visionKD){
    if($sizeAudit.n -ne 22248 -or $sizeAudit.val -ne $balance.val -or $sizeAudit.parent -ne $compHash -or
       $sizeAudit.anchor -ne $balHash -or $sizeAudit.rows.Count -ne 3 -or $sizeAudit.threshold -ne .5 -or
       $sizeAudit.area -ne .01 -or $sizeAudit.modes.Count -ne 5){throw 'Different size study'}
    foreach($job in 'q_vision','p_all','p_visual_kd'){
        $r=$sizeAudit.rows[$job]
        $src=if($job -eq 'p_visual_kd'){$d.visionKD.rows[$job]}else{$parts.rows[$job]}
        $ctrl=if($job -eq 'p_visual_kd'){$src.change}else{$src.baseline}
        if($r.det -ne $src.det -or $r.weights -ne $src.weights){throw 'Different size source'}
        foreach($field in $limits+@('cd','small','small_miss','tiny_miss')){
            if($r.baseline[$field] -ne $ctrl[$field]){throw 'Changed size reference'}
        }
        foreach($k in $sizeAudit.modes){
            $z=$r.modes[$k]
            if(($z.routes|Measure-Object -Sum).Sum -ne 22248){throw 'Missing size decisions'}
            $item=@{change=$z.change;vs_control=$z.vs_base;vs_qwen=$z.vs_control}
            Test-ChangeComparison $item $ctrl $r.modes.control.change $d.joint.tiles $limits
        }
    }
    $d.sizeStudy=$sizeAudit
}
$presence=Read-CheckedStudy 'cd-presence' 'CHANGE_PRESENCE' 'e76a297766e0f5abbb793308b66bad0100dcf1498b82ed78e24a67fd089edafc' '6785f29db4143abad924458509d862325d6e368177b9a653b355746300dcb7c3' 0
if($presence -and $d.sizeStudy){
    if($presence.n -ne 22248 -or $presence.val -ne $sizeAudit.val -or $presence.plan -ne 'e3106c61464472002ec095d2360890490e83ac186bf6e000a4082988572159e8' -or
       $presence.reference -ne '37abbf22842769714c674dd098858d82e00195351caaf78fe74ae6dd25d0c04d' -or
       $presence.source_plan -ne $sizeAudit.plan -or $presence.threshold -ne .5 -or $presence.area -ne .01 -or
       $presence.rows.Count -ne 3 -or $presence.seed -ne 42 -or $presence.repeats -ne 2000 -or
       ($presence.modes -join ',') -ne 'confirm,rescue,stable,shrink'){throw 'Changed presence comparison'}
    foreach($job in 'q_vision','p_all','p_visual_kd'){
        $v=$presence.rows[$job]
        $original=$sizeAudit.rows[$job]
        $confirm=$original.modes.confirm.change
        if($v.weights -ne $original.weights -or $v.det -ne $original.det){throw 'Changed presence model'}
        foreach($field in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
            if($v.baseline[$field] -ne $original.baseline[$field] -or $v.modes.confirm.change[$field] -ne $confirm[$field]){
                throw 'Different presence baseline'
            }
        }
        foreach($k in $presence.modes){
            $z=$v.modes[$k]
            $tr=$z.transitions
            if(($z.routes|Measure-Object -Sum).Sum -ne 22248 -or $z.routes.Count -ne 3 -or
               $z.vs_base.transition.loss[0] -ne $tr.lost_blank+$tr.lost_disjoint -or
               $z.vs_base.transition.gain[0] -ne $tr.gained_blank+$tr.gained_disjoint -or
               ($k -ne 'confirm' -and $tr.lost_blank) -or
               ($k -in 'stable','shrink' -and ($tr.gained_blank -or $z.vs_base.empty.added -or $z.vs_base.empty.removed)) -or
               $z.localization.gained_half-$z.localization.lost_half -ne $z.change.areas.small.half-$v.baseline.areas.small.half){
                throw 'Unexpected change transitions'
            }
            $item=@{change=$z.change;vs_control=$z.vs_base;vs_qwen=$z.vs_confirm}
            Test-ChangeComparison $item $v.baseline $confirm $d.joint.tiles $limits
        }
    }
    $d.presenceStudy=$presence
}
$geometry=Read-CheckedStudy 'cd-geometry' 'CHANGE_GEOMETRY' '37348d90cb67fba6d4cca16af289633401bc64f28b26a0c4f0aa682f38fc2bbf' '01239307db7f9a4fd932184d0d3e967a500893890bedcb37204231d56902debb' 4
if($geometry -and $d.presenceStudy){
    $g=$geometry
    if($g.plan -ne '006a9cb1f0c934f70d25a98bae76a0927a90483e5cca953e4c3dfd94d0242b42' -or $g.reference -ne 'e76a297766e0f5abbb793308b66bad0100dcf1498b82ed78e24a67fd089edafc' -or
       $g.parent -ne $presence.plan -or $g.job -ne 'p_visual_kd' -or $g.val -ne $presence.val -or
       $g.n -ne 22248 -or $g.small -ne 3964 -or $g.threshold -ne 0.5 -or $g.connectivity -ne 8 -or
       $g.distance -ne 'chessboard' -or $g.rows.Count -ne 3 -or ($g.bins -join ',') -ne 'blank,1-2,3-8,9-32,33+'){
        throw 'Wrong geometry report'
    }
    $expected=@()
    foreach($method in 'confirm','stable','shrink'){
        $ctx=$presence.rows.p_visual_kd.modes[$method]
        foreach($directionGeo in 'lost','gained'){
            $entry=$g.rows[$method][$directionGeo]
            $geoTransitions=$ctx.transitions
            $blank=$geoTransitions[$directionGeo+'_blank']
            $other=$geoTransitions[$directionGeo+'_disjoint']
            if($entry.blank -ne $blank -or $entry.gap_blank -ne $blank -or $entry.n -ne $blank+$other -or
               $entry.partial+$entry.separate -ne $other -or $entry.from_match+$entry.from_joint -ne $entry.n -or
               $entry.to_control+$entry.to_equal -ne $entry.n -or
               $entry.'gap_1-2'+$entry.'gap_3-8'+$entry.'gap_9-32'+$entry.'gap_33+' -ne $other){
                throw 'Unexpected geometry counts'
            }
            if($method -eq 'confirm'){
                foreach($kind in 'blank','partial','separate'){
                    if($entry[$kind] -gt 0){$expected+=($directionGeo+'_'+$kind)}
                }
            }
        }
    }
    $proof=@((& $Connect -Command 'cd work/runs/maps-v1/cd-geometry && sha256sum private-gallery.json private-index.json plan.json') -split '\r?\n'|Where-Object {$_})
    if($proof.Count -ne 3 -or $proof[0] -ne "$($g.gallery)  private-gallery.json" -or
       $proof[1] -ne "$($g.index)  private-index.json" -or $proof[2] -ne "$($g.plan)  plan.json"){
        throw 'Changed transition gallery'
    }
    $place=Join-Path $Dir 'private-change-geometry.json'
    if(!(Test-Path -LiteralPath $place) -or (Get-FileHash -LiteralPath $place).Hash -ne $g.gallery){
        $tmp="$place.$PID.tmp"
        try{
            & $Connect -Download 'work/runs/maps-v1/cd-geometry/private-gallery.json' -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $g.gallery){throw 'Changed geometry gallery'}
            [IO.File]::Move($tmp,$place,$true)
        }finally{
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $geometryGallery=[IO.File]::ReadAllText($place)|ConvertFrom-Json -AsHashtable
    if($geometryGallery.Count -ne $expected.Count -or $g.examples.Count -ne $expected.Count){throw 'Incomplete case gallery'}
    foreach($k in $expected){
        $item=$geometryGallery[$k]
        if(!$item.prompt -or $k -notin $g.examples -or $item.source -notin 'joint','match' -or
           $item.expert -notin 'control','equal' -or $item.old.Count -ne 5 -or $item.new.Count -ne 5 -or
           $item.old[3] -ne $item.new[3] -or $item.old[4] -ne $item.new[4] -or
           $item.old[4] -notin 262144,1048576 -or $item.old[3] -le 0 -or $item.old[3]*100 -gt $item.old[4] -or
           (($k -like 'lost_*') -ne ($item.old[0] -gt 0)) -or (($k -like 'gained_*') -ne ($item.new[0] -gt 0)) -or
           (($k -like '*_blank') -ne ($null -eq $item.gap))){throw 'Unmatched geometry case'}
        foreach($f in 'before','after','truth','original','candidate'){
            if($item[$f] -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Invalid geometry preview'}
        }
    }
    $d.changeGeometry=@{audit=$g;photos=$geometryGallery}
}
function Add-ChangeIslands {
    $cmd=@'
cd work/runs/maps-v1/cd-islands 2>/dev/null || exit 0
test -s prepared.json || exit 0
set -e
sha256sum plan.json prepared.json private-roster.json
if flock -n run.lock true; then echo idle; else echo running; fi
for i in 0 1 2 3 4 5 6 7;do
    if test -s "progress$i.json";then base64 -w0 "progress$i.json"; echo;else echo pending;fi
done
if test -s status.json; then base64 -w0 status.json; echo;else echo pending;fi
if test -s verified.sha256;then
    sha256sum -c --status verified.sha256
    wc -l < verified.sha256
    sha256sum audit.json
fi
'@
    $lines=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if(!$lines.Count){return}
    $planId='449096a6c90f99a240fd266e94ac63ee2e331054efa5f2af60b8219f83bc4cf4'
    $bindingId='16a926dfe952d7beb61b9a389e9d594dd2004663d01a2bcfa699835149b02098'
    if($lines.Count -notin 13,15 -or $lines[0] -ne "$planId  plan.json" -or
       $lines[1] -ne "$bindingId  prepared.json" -or $lines[3] -notin 'running','idle' -or
       $lines[2] -ne 'a913e11c09ae31e90aaba36225425827b823e37461cb5f716a64613624ebc90f  private-roster.json'){
        throw 'Wrong small-component experiment'
    }
    $summary=@{n=0;total=1511;stage='match';running=($lines[3] -eq 'running');shards=0}
    foreach($i in 0..7){
        if($lines[$i+4] -eq 'pending'){continue}
        $v=ConvertFrom-MapPanelPayload $lines[$i+4]
        if($v.binding -ne $bindingId -or $v.total -ne (189-[int]($i -eq 7)) -or $v.n -lt 1 -or $v.n -gt $v.total){
            throw 'Different match progress'
        }
        $summary.n+=$v.n
        if($v.n -eq $v.total){$summary.shards++}
    }
    if($lines[12] -ne 'pending'){
        $v=ConvertFrom-MapPanelPayload $lines[12]
        if($v.binding -ne $bindingId -or $v.stage -notin 'score','check' -or $v.total -lt 1511 -or
           $v.total -gt 22248 -or $v.n -lt 1 -or $v.n -gt $v.total){throw 'Invalid component evaluation'}
        if($summary.shards -eq 8){
            $summary.n=$v.n
            $summary.total=$v.total
            $summary.stage=$v.stage
        }
    }
    $d.islands=$summary
    if($lines.Count -ne 15 -or $summary.shards -ne 8){return}
    # A second, independent replay updates the same progress file after sealing.
    if($summary.stage -eq 'check' -and $summary.n -lt $summary.total -and [int]$lines[13] -eq 12){return}
    if($summary.stage -ne 'check' -or $summary.n -ne $summary.total -or [int]$lines[13] -ne 12){
        throw 'Incomplete small-component verification'
    }
    $summary.stage='verified'
    $file=Join-Path $PSScriptRoot '../docs/CHANGE_ISLANDS_AUDIT.json'
    if(!(Test-Path -LiteralPath $file) -or !$d.presenceStudy){return}
    $a=[IO.File]::ReadAllText($file)|ConvertFrom-Json -AsHashtable
    if($lines[14] -ne "$((Get-FileHash -LiteralPath $file).Hash)  audit.json" -or
       $a.plan -ne $planId -or $a.prepared -ne $bindingId -or $a.parent -ne $d.presenceStudy.plan -or
       $a.reference -ne 'e76a297766e0f5abbb793308b66bad0100dcf1498b82ed78e24a67fd089edafc' -or $a.train -ne $d.train -or
       $a.val -ne $d.presenceStudy.val -or $a.n -ne 22248 -or $a.match_pairs -ne 1511 -or $a.active -ne $summary.total -or
       $a.matched -ne 'bounded - shrink' -or $a.primary -ne 'p_visual_kd bounded - compact' -or
       $a.reporter['scripts/change_islands.py'] -ne 'efc75490cdd8b13789c95c48b4daf673b4ae3cecb7ff2a88f4f81f191961fe5a' -or
       $a.reporter['scripts/island_report.py'] -ne 'f323446547a38735e5c33ed0e36986118d62bfa6bf49b07b5e6e3725c4595557' -or
       $a.threshold -ne .5 -or $a.small -ne .01 -or $a.connectivity -ne 8 -or $a.workers.Count -ne 8 -or
       $a.rows.Count -ne 3 -or $a.seed -ne 42 -or $a.repeats -ne 2000 -or
       ($a.modes -join ',') -ne 'shrink,detached,bounded,small,small_bounded'){
        throw 'Wrong region comparison'
    }
    foreach($job in 'p_visual_kd','p_all','q_vision'){
        $ref=$d.presenceStudy.rows[$job]
        $v=$a.rows[$job]
        if($v.det -ne $ref.det -or $v.weights -ne $ref.weights -or $v.modes.Count -ne 5 -or
           $v.joint+$v.match -ne 22248-$ref.modes.shrink.routes[0]){throw 'Different component dispatch'}
        foreach($field in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
            if($v.baseline[$field] -ne $ref.baseline[$field] -or
               $v.modes.shrink.change[$field] -ne $ref.modes.shrink.change[$field]){throw 'Different reference result'}
        }
        foreach($k in $a.modes){
            $z=$v.modes[$k]
            if($z.vs_base.empty.added -or $z.vs_base.empty.removed -or $z.change.blank -ne $ref.baseline.blank -or
               $z.modified -lt 0 -or $z.modified -gt $v.joint+$v.match -or $z.restored -gt $z.modified -or
               $z.localization.gained_half-$z.localization.lost_half -ne $z.change.areas.small.half-$v.baseline.areas.small.half){
                throw 'Different island transitions'
            }
            $item=@{change=$z.change;vs_control=$z.vs_base;vs_qwen=$z.vs_shrink}
            Test-ChangeComparison $item $v.baseline $ref.modes.shrink.change $d.joint.tiles $limits
        }
    }
    $summary.audit=$a
}
Add-ChangeIslands
$bySize=Read-CheckedStudy 'cd-regimes' 'CHANGE_REGIMES' 'f98d551d743a32e201f612a4a7ed6f6c6395f55132a20f42d019bc9e8bef1e73' 'afd7a49febb7f8d97fe314fca62b28860c440d9d3963a628de0546eb5d54329f' 2
if($bySize -and $d.islands.audit){
    $original=$d.islands.audit
    if($bySize.parent -ne $original.plan -or $bySize.plan -ne '2e0e2e53db36c218b2c3f012cba828c60e8d9832deaad56277afc3a1d2fcf377' -or
       $bySize.reference -ne '9ebe82e66a37473509af278bff896c0220210e076883b2c529064ea4d2192244' -or $bySize.val -ne $original.val -or
       $bySize.predictions -ne $original.predictions -or $bySize.n -ne 22248 -or
       $bySize.threshold -ne .5 -or $bySize.small -ne .01 -or $bySize.rows.Count -ne 3 -or
       $bySize.primary -ne 'p_visual_kd proposal_small - compact' -or
       ($bySize.arms -join ',') -ne 'both_small,crossing,both_large,proposal_small'){
        throw 'Unexpected foreground-size comparison'
    }
    foreach($job in 'p_visual_kd','p_all','q_vision'){
        $v=$bySize.rows[$job]
        $ref=$original.rows[$job]
        if($v.weights -ne $ref.weights -or $v.det -ne $ref.det -or $v.pieces.Count -ne 4){
            throw 'Wrong change model for size comparison'
        }
        foreach($arm in $bySize.arms){
            $q=$v.pieces[$arm]
            if($q.eligible -ne $q.empty+$q.small_n+$q.large_n -or
               $q.tp_large -ne $q.change.areas.large.tp-$v.baseline.areas.large.tp -or
               $q.fp_large -ne $q.change.areas.large.fp-$v.baseline.areas.large.fp -or
               $q.change.blank -ne $v.baseline.blank -or $q.vs_base.empty.added -or $q.vs_base.empty.removed){
                throw 'Different change subset'
            }
            $item=@{change=$q.change;vs_control=$q.vs_base;vs_qwen=$q.vs_base}
            Test-ChangeComparison $item $v.baseline $v.baseline $d.joint.tiles $limits
        }
        $b=$v.pieces
        if($b.proposal_small.eligible -ne $b.both_small.eligible+$b.crossing.eligible -or
           $b.proposal_small.eligible+$b.both_large.eligible -ne $ref.joint+$ref.match){
           throw 'Invalid coverage by predicted mask size'
        }
        foreach($field in $limits+@('small_miss','tiny_miss','blank','disjoint')){
            $n=$v.baseline[$field]
            if($n -ne $ref.baseline[$field] -or $v.bounded[$field] -ne $ref.modes.bounded.change[$field] -or
               $b.proposal_small.change[$field]-$n -ne $b.both_small.change[$field]+$b.crossing.change[$field]-2*$n -or
               $v.bounded[$field] -ne $b.proposal_small.change[$field]+$b.both_large.change[$field]-$n){
                throw 'Non-additive change error counts'
            }
        }
    }
    $d.islands.regimes=$bySize
}
$consensus=Read-CheckedStudy 'cd-consensus' 'CHANGE_CONSENSUS' '05a40977f3ea3a1d5a1340a76e286b26a051c46e882181d181fd7694776ef7a7' '11a349ba0063f33348d50ba50deeaf81e680bc23e3383a963919d167768291b6' 2
if($consensus -and $d.islands.regimes){
    $prev=$d.islands.regimes
    if($consensus.reference -ne 'f98d551d743a32e201f612a4a7ed6f6c6395f55132a20f42d019bc9e8bef1e73' -or
       $consensus.plan -ne '1af0c945653bd45c5a09dc27d759889973b18293ff33752a523b5e86fe506d9c' -or $consensus.val -ne $prev.val -or
       $consensus.n -ne 22248 -or $consensus.threshold -ne .5 -or $consensus.small -ne .01 -or
       $consensus.primary -ne 'p_visual_kd restore - both_large' -or
       ($consensus.arms -join ',') -ne 'restore,vote' -or $consensus.rows.Count -ne 3 -or
       ($consensus.segment.seven -join ',') -ne ($prev.segment.seven -join ',')){throw 'Unverified pixel review'}
    foreach($job in 'p_visual_kd','p_all','q_vision'){
        $row=$consensus.rows[$job]
        $r=$prev.rows[$job]
        if($row.weights -ne $r.weights -or $row.det -ne $r.det -or $row.modes.Count -ne 2 -or
           $row.eligible -ne $r.pieces.both_large.eligible){throw 'Changed pixel review inputs'}
        foreach($metric in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
            if($row.baseline[$metric] -ne $r.baseline[$metric] -or
               $row.control[$metric] -ne $r.pieces.both_large.change[$metric]){throw 'Changed area controls'}
        }
        foreach($arm in $consensus.arms){
            $z=$row.modes[$arm]
            $t=@{change=$z.change;vs_control=$z.vs_bounded;vs_qwen=$z.vs_base}
            Test-ChangeComparison $t $row.control $row.baseline $d.joint.tiles $limits
            if($z.change.any_empty -ne $row.baseline.any_empty -or $z.change.blank -ne $row.baseline.blank -or
               $z.change.areas.small.half-$row.baseline.areas.small.half -ne $z.localization.gained_half-$z.localization.lost_half -or
               $z.change.areas.small.half-$row.control.areas.small.half -ne $z.matched.gained_half-$z.matched.lost_half){
                throw 'Wrong pixel transitions'
            }
        }
    }
    $d.islands.consensus=$consensus
}
$anchors=Read-CheckedStudy 'map-anchors' 'MAP_ANCHORS' 'ed254cf3f9182c971fd7ce3d695250b2c43f7712a1c1872293cccc003fb0857f' '33155490e0abe218e49c40fbc5118a87a94851ba153c10ff941d811f86c27126' 5
if($anchors -and $d.pathReview.audit){
    $ref=$d.pathReview.audit
    if($anchors.reference -ne '7a69a1af7f771cc885ee9fa2d080120221a0a2848417c9f2f06556dc4c44c5e5' -or
       $anchors.plan -ne '07dbfde756eb57b5277313a1f19e62a2a4c7fcc59ee1ce2300288c58bd0475a5' -or $anchors.val -ne $ref.val -or
       $anchors.unique -ne 500 -or $anchors.n -ne 1000 -or $anchors.groups -ne 79 -or
       $anchors.eligible -le 0 -or $anchors.rows.Count -ne 5 -or $anchors.edits.Count -ne 3 -or
       $anchors.effects.Count -ne 8 -or $anchors.weights -ne $ref.weights){throw 'Unverified map anchors'}
    foreach($k in 'path_square','local_hard'){
        foreach($name in $ref.rows[$k].counts.Keys){
            foreach($field in $ref.rows[$k].counts[$name].Keys){
                if($anchors.rows[$k].counts[$name][$field] -ne $ref.rows[$k].counts[$name][$field]){
                    throw 'Different anchor baseline'
                }
            }
        }
    }
    $branches='anchor_space','anchor_color','anchor_path'
    foreach($k in $branches){
        $v=$anchors.edits[$k]
        $net=0
        foreach($i in 0..10){$net+=$anchors.rows[$k].matrix[$i][$i]-$anchors.rows.local_hard.matrix[$i][$i]}
        if($v.changed -gt $anchors.eligible -or $v.corrected+$v.damaged -gt $v.changed -or
           $v.corrected-$v.damaged -ne $net -or $v.band_before -ne $ref.edits.local_hard.band_wrong -or
           $v.band -ne $ref.edits.local_hard.band -or $v.valid -ne $ref.edits.local_hard.valid -or
           $v.band_wrong -ne $v.band_before+$v.band_damaged-$v.band_corrected){throw 'Wrong anchor totals'}
        foreach($name in 'local_hard','path_square'){
            $x=$anchors.effects["$k − $name"]
            if(!$x -or [Math]::Abs(($anchors.rows[$k].seven[0]-$ref.rows[$name].seven[0])*100-$x.macro[0]) -gt 1e-8 -or
               [Math]::Abs(($anchors.rows[$k].seven[1]-$ref.rows[$name].seven[1])*100-$x.edge[0]) -gt 1e-8){
                throw 'Different anchor effects'
            }
        }
    }
    Import-VerifiedMapGallery 'map-anchors' $anchors.gallery $anchors.scores $branches
    $d.mapAnchors=$anchors
}
$pairedMaps=@{}
foreach($source in 'reader','paths'){
    if($source -eq 'reader'){
        $r=Read-CheckedStudy 'land-recovery/reader' 'LAND_RECOVERY_READER' '052a70a9918c0b1a59de2f3ba5baff0ee5462dde9c96f8b604118302a9f4d0d5' '17cb48e3346e83adc98355e20346f38ff8b49c04c5600d5c12fdf5792b37ceef' 0
        $original=$d.registeredReader.audit
        $expected='df3ebbc787b7e55e8d41bc252e6a5ed14bd4d6fdf65d36aa2a590592c93917d9'
    }else{
        $r=Read-CheckedStudy 'land-recovery/paths' 'LAND_RECOVERY_PATHS' '5ea107335a44c11a3096e4a024e2840bdba6648a867046a921155f3fbad12571' 'ab9e717820ec49d74c25b51d88551e5f921822476f800d13ec66b9b1bf5abd34' 0
        $original=$d.landPaths.audit
        $expected='358c44fc6a118f5226f40ee71ac4282ae9ee9f1eb93db8a151d4a174c1a80b67'
    }
    if(!$r -or !$original -or !$d.landConsensus){continue}
    if($r.study -ne $source -or $r.source -ne $expected -or $r.model -ne $original.plan -or
       $r.baseline -ne (Get-FileHash -LiteralPath $consensusFile).Hash -or $r.rows.Count -ne 10 -or
       $r.val -ne $d.landConsensus.val -or !$r.diagnostic){throw 'Wrong shared-error study'}
    foreach($label in $r.rows.Keys){
        $row=$r.rows[$label]
        $x=$d.maskLimits.land.rows[$label]
        if($row.support[0] -ne $x.shared_fn -or $row.support[3] -ne $x.shared_fp){throw 'Different error support'}
        foreach($k in $row.rows.Keys){
            $v=$row.rows[$k]
            $gain=($v.recovered|Measure-Object -Sum).Sum
            $removed=($v.cleared|Measure-Object -Sum).Sum
            if($v.fn -ne $x.shared_fn-$gain+$v.lost+$v.disputed_fn -or
               $v.fp -ne $x.shared_fp-$removed+$v.new_fp+$v.disputed_fp){throw 'Incorrect shared-error counts'}
            if($k -eq $r.anchor){
                if($gain+$removed+$v.new_fp+$v.lost -ne 0){throw 'Wrong negative control'}
            }else{
                foreach($f in 'tp','fp','fn'){
                    if($v[$f] -ne $original.rows[$k].counts[$label][$f]){throw 'Changed map counts'}
                }
            }
        }
    }
    $pairedMaps[$source]=$r
}
if($pairedMaps.Count){$d.newMaps=$pairedMaps}
$pathsArchive=Join-Path $PSScriptRoot '../docs/PATH_DISPATCH_AUDIT.json'
if($d.landPaths.audit -and $d.visionKD -and (Test-Path -LiteralPath $pathsArchive)){
    $proof=@((& $Connect -Command 'cd work/runs/maps-v1/auto-paths && sha256sum plan.json smoke.json audit.json checked.json') -split '\r?\n'|Where-Object {$_})
    $r=[IO.File]::ReadAllText($pathsArchive)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $pathsArchive).Hash
    $old=$d.visionKD.rows.p_visual_kd
    if($proof.Count -ne 4 -or $proof[0] -ne "$($r.plan)  plan.json" -or $proof[1] -ne "$($r.smoke)  smoke.json" -or
       $proof[2] -ne "$sha  audit.json" -or $proof[3] -ne '415d1fa564bc5de448d5b545b4a3158f5d1df29bf954657393c491f484bf0117  checked.json' -or $sha -ne '8c2020afde6ff609b404dee907bf045f7dffab2c5bec8beca7bc28b4c7532235' -or
       $r.policy -ne 'auto-paths' -or $r.job -ne 'p_visual_kd' -or $r.source -ne $hashes.p_visual_kd -or
       $r.land -ne (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot '../docs/LAND_PATHS_AUDIT.json')).Hash -or
       $r.train -ne $d.train -or $r.val -ne $d.scaleSegment.val -or $r.cd -ne $d.scaleChange.val -or
       $r.weights -ne $old.weights -or $r.detector_n -ne 2784 -or $r.det -ne $old.det -or $r.arm -ne 'path_square' -or
       $r.segment.n -ne 1000 -or $r.segment.unique -ne 500 -or $r.segment.groups -ne 79 -or
       $r.segment.wordings -ne 2 -or ($r.routes -join ',') -ne ($old.routes -join ',')){throw 'Wrong automatic map review'}
    foreach($i in 0..1){
        if($r.segment.seven[$i] -ne $d.landPaths.audit.rows.path_square.seven[$i] -or
           $r.control.seven[$i] -ne $d.visionKD.segment.seven[$i]){throw 'Wrong dispatch scores'}
    }
    foreach($f in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
        if($r.change[$f] -ne $old.change[$f]){throw 'Unexpected temporal difference'}
    }
    $d.pathDispatch=$r
}
$generatedFile=Join-Path $PSScriptRoot '../docs/GENERATED_DISPATCH_AUDIT.json'
if($d.pathDispatch -and $d.pathReview.audit -and (Test-Path -LiteralPath $generatedFile)){
    $proof=@((& $Connect -Command 'cd work/runs/maps-v1/auto-generated && sha256sum plan.json smoke.json audit.json checked.json') -split '\r?\n'|Where-Object {$_})
    $r=[IO.File]::ReadAllText($generatedFile)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $generatedFile).Hash
    $prev=$d.pathDispatch
    $review=$d.pathReview.audit
    if($proof.Count -ne 4 -or $proof[0] -ne "$($r.plan)  plan.json" -or $proof[1] -ne "$($r.smoke)  smoke.json" -or
       $proof[2] -ne "$sha  audit.json" -or $proof[3] -ne '85ec6fa85d6467f1f17bac08f88daf63ea1ec1c3c2db168e76a390921c216ec0  checked.json' -or $sha -ne 'b4a12813164a7890283e5b381e5816fa66807b9303fcbb62756fd28944dafb1b' -or
       $r.policy -ne 'auto-generated' -or $r.arm -ne 'local_hard' -or $r.job -ne $prev.job -or
       $r.prior -ne '8c2020afde6ff609b404dee907bf045f7dffab2c5bec8beca7bc28b4c7532235' -or
       $r.land -ne '7a69a1af7f771cc885ee9fa2d080120221a0a2848417c9f2f06556dc4c44c5e5' -or $r.source -ne $prev.source -or
       $r.weights -ne $prev.weights -or $r.train -ne $prev.train -or $r.val -ne $prev.val -or
       $r.cd -ne $prev.cd -or $r.detector_n -ne 2784 -or $r.det -ne $prev.det -or
       ($r.routes -join ',') -ne ($prev.routes -join ',') -or $r.segment.n -ne 1000 -or
       $r.segment.unique -ne 500 -or $r.segment.groups -ne 79 -or $r.segment.wordings -ne 2 -or
       $r.effects.Count -ne 3){throw 'Different generated dispatch'}
    foreach($metric in 'seven','ten'){
        foreach($i in 0..1){
            if($r.segment[$metric][$i] -ne $review.rows.local_hard[$metric][$i] -or
               $r.control[$metric][$i] -ne $prev.segment[$metric][$i] -or
               $r.compact[$metric][$i] -ne $prev.control[$metric][$i]){throw 'Different generated scores'}
        }
    }
    foreach($field in 'macro','edge'){
        foreach($i in 0..2){
            if($r.effects['generated − paths'][$field][$i] -ne $review.effects['local_hard − path_square'][$field][$i] -or
               $r.effects['paths − compact'][$field][$i] -ne $prev.effect[$field][$i]){throw 'Changed paired comparison'}
        }
    }
    foreach($f in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
        if($r.change[$f] -ne $prev.change[$f]){throw 'Different change response'}
    }
    $d.generatedDispatch=$r
}
$queryFile=Join-Path $PSScriptRoot '../docs/GENERATED_QUERY_AUDIT.json'
if($d.generatedDispatch -and $d.visionAll -and $d.visionKD -and (Test-Path -LiteralPath $queryFile)){
    $proof=@((& $Connect -Command 'cd work/runs/maps-v1/generated-query && sha256sum plan.json smoke.json audit.json checked.json') -split '\r?\n'|Where-Object {$_})
    $q=[IO.File]::ReadAllText($queryFile)|ConvertFrom-Json -AsHashtable
    $prior=$d.generatedDispatch
    $hash=(Get-FileHash -LiteralPath $queryFile).Hash
    if($proof.Count -ne 4 -or $proof[0] -ne "$($q.plan)  plan.json" -or $proof[1] -ne "$($q.smoke)  smoke.json" -or
       $proof[2] -ne "$hash  audit.json" -or $proof[3] -ne 'cd759465f4137f27fa160db2d9e198a3705ab52610027dd8c47bc80243f162c1  checked.json' -or
       $hash -ne '5fe37baf23a654713835a194e2df5d4993fd2d549db8a8ea2738af45aab4d14b' -or $q.plan -ne '1184695643722c561827be5c36c356318dae7a9ad8103897ef9521f264457468' -or
       $q.reference -ne 'b4a12813164a7890283e5b381e5816fa66807b9303fcbb62756fd28944dafb1b' -or $q.vision.visual_kd -ne $prior.reference -or
       $q.vision.visual_all -ne '43c08266f19e42983f436a6f7dd7fd3cc1074a911be9e97cc3908cae894d2aff' -or
       $q.train -ne $prior.train -or $q.sat -ne $prior.val -or $q.cd -ne $prior.cd -or
       $q.policy -ne 'auto-generated' -or ($q.primary -join ',') -ne 'p_visual_kd,q_visual_all' -or
       $q.n -ne 22248 -or $q.detector_n -ne 2784 -or $q.rows.Count -ne 4 -or $q.contrasts.Count -ne 3 -or
       $q.segment.unique -ne 500 -or $q.segment.n -ne 1000 -or $q.segment.wordings -ne 2 -or
       $q.segment.groups -ne 79 -or ($q.segment.seven -join ',') -ne ($prior.segment.seven -join ',')){
        throw 'Unverified query checkpoint'
    }
    $high=$q.rows.q_visual_all.change
    foreach($k in 'p_visual_kd','q_visual_kd','p_visual_all','q_visual_all'){
        $src=if($k.EndsWith('_all')){$d.visionAll}else{$d.visionKD}
        $r=$q.rows[$k]
        $a=$src.rows[$k]
        if($q.sources[$k] -ne $src.sources[$k] -or $r.weights -ne $a.weights -or
           $r.det -ne $a.det -or ($r.routes -join ',') -ne ($a.routes -join ',') -or
           $r.change.areas.small.half -ne $a.change.areas.small.half){throw 'Wrong query sources'}
        foreach($f in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
            if($r.change[$f] -ne $a.change[$f]){throw 'Different query change result'}
        }
        if($k -eq 'q_visual_all'){continue}
        $b=$q.contrasts[$k]
        $m=$b.localization
        $e=$b.effect
        $comp=@{change=$high;vs_control=$e;vs_qwen=$e}
        Test-ChangeComparison $comp $r.change $r.change $d.joint.tiles $limits
        $totals=@{n=22248;small=3964;gained=$e.transition.gain[0];lost=$e.transition.loss[0];fp=$e.fp_delta.fp;small_fp=$e.fp_delta.small_fp}
        foreach($field in $totals.Keys){
            $u=$b.by_route
            if($u.shared_expert[$field]+$u.both_qwen[$field]+$u.switched[$field] -ne $totals[$field]){
                throw 'Query route totals differ'
            }
        }
        if($m.gained_half-$m.lost_half -ne $high.areas.small.half-$r.change.areas.small.half -or
           $m.matrix[0][0] -ne $e.transition.both_missed -or $e.empty.added-$e.empty.removed -ne $e.fp_delta.any_empty){
            throw 'Query localization totals differ'
        }
    }
    $d.generatedQuery=$q
}
$voteFile=Join-Path $PSScriptRoot '../docs/CONSENSUS_DISPATCH_AUDIT.json'
if($d.generatedDispatch -and $d.islands.consensus -and (Test-Path -LiteralPath $voteFile)){
    $proof=@((& $Connect -Command 'cd work/runs/maps-v1/auto-consensus && sha256sum plan.json smoke.json audit.json checked.json') -split '\r?\n'|Where-Object {$_})
    $v=[IO.File]::ReadAllText($voteFile)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $voteFile).Hash
    $prior=$d.generatedDispatch
    $r=$d.islands.consensus.rows.p_visual_kd
    $approved=$r.modes.vote
    if($proof.Count -ne 4 -or $proof[0] -ne "$($v.plan)  plan.json" -or $proof[1] -ne "$($v.smoke)  smoke.json" -or
       $proof[2] -ne "$sha  audit.json" -or $proof[3] -ne 'a0fbf840fb582a1182ddef478b45f991a895f87c1ea8364d56a20a0c3762b2bf  checked.json' -or
       $sha -ne '2ecce40ce032fb48c8d5a1f0a011736a1a10d01dd1cb22d52e95aa38617ed26c' -or $v.plan -ne '5f7a827c96ab2c8fb1bbb40bf14b03685f1682e973476845620fc3647e41b3ee' -or $v.policy -ne 'auto-consensus' -or
       $v.arm -ne 'vote' -or $v.reference -ne 'b4a12813164a7890283e5b381e5816fa66807b9303fcbb62756fd28944dafb1b' -or $v.vote -ne '05a40977f3ea3a1d5a1340a76e286b26a051c46e882181d181fd7694776ef7a7' -or
       $v.job -ne $prior.job -or $v.weights -ne $prior.weights -or $v.weights -ne $r.weights -or
       $v.train -ne $prior.train -or $v.sat -ne $prior.val -or $v.cd -ne $prior.cd -or $v.n -ne 22248 -or
       $v.det -ne $prior.det -or $v.detector_n -ne 2784 -or $v.eligible -ne $r.eligible -or
       $v.modified -le 0 -or $v.modified -gt $v.eligible -or $v.segment.n -ne 1000 -or
       $v.segment.unique -ne 500 -or $v.segment.groups -ne 79 -or $v.segment.wordings -ne 2 -or
       ($v.segment.seven -join ',') -ne ($prior.segment.seven -join ',') -or
       ($v.segment.ten -join ',') -ne ($prior.segment.ten -join ',')){throw 'Changed vote inputs'}
    foreach($field in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
        if($v.change[$field] -ne $approved.change[$field]){throw 'Different consensus vote'}
    }
    $pair=@{change=$v.change;vs_control=$v.vs_base;vs_qwen=$v.vs_base}
    Test-ChangeComparison $pair $prior.change $prior.change $d.joint.tiles $limits
    $d.voteDispatch=$v
}
$overlapFile=Join-Path $PSScriptRoot '../docs/CHANGE_OVERLAP_AUDIT.json'
if($d.voteDispatch -and (Test-Path -LiteralPath $overlapFile)){
    $proof=@((& $Connect -Command 'cd work/runs/maps-v1/cd-overlap && sha256sum plan.json audit.json checked.json') -split '\r?\n'|Where-Object {$_})
    $o=[IO.File]::ReadAllText($overlapFile)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $overlapFile).Hash
    $v=$d.voteDispatch
    $b=$d.generatedDispatch.change
    if($proof.Count -ne 3 -or $proof[0] -ne "$($o.plan)  plan.json" -or $proof[1] -ne "$sha  audit.json" -or
       $proof[2] -ne '990260a3df19439433aab47bcae3500f2c5a0590ed3f1bda2bceac1d25c3f352  checked.json' -or $sha -ne '9ea8aa11bf72db5f024eee847efbcee3338c52c741fc0e9f109745147d3228c2' -or
       $o.plan -ne '90c7111d26f10a510f5e588fae6c42be6b423274c89760413e4d35d7901b2397' -or $o.job -ne $v.job -or $o.source -ne $v.vote -or
       $o.train -ne $v.train -or $o.val -ne $v.cd -or $o.weights -ne $v.weights -or $o.det -ne $v.det -or
       $o.threshold -ne 0.5 -or $o.n -ne 22248 -or ($o.selection|Measure-Object -Sum).Sum -ne 22248 -or
       ($o.models -join ',') -ne 'joint,control,equal,sparse,local'){throw 'Changed overlap protocol'}
    foreach($field in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
        if($o.baseline[$field] -ne $b[$field]){throw 'Different compact baseline'}
    }
    $pair=@{change=$o.routed.change;vs_control=$o.routed.vs_base;vs_qwen=$o.routed.vs_base}
    Test-ChangeComparison $pair $b $b $d.joint.tiles $limits
    foreach($k in 'all','small','large'){
        $row=$o.rows[$k]
        $e=$row.pixels
        if($row.n -ne @{all=22248;small=3964;large=5681}[$k] -or $row.votes.Count -ne 5 -or
           $e.fn+$e.tp -ne $e.positive -or $row.votes[4][1] -ne $e.fp -or
           [Math]::Abs($e.iou-$e.tp/($e.positive+$e.fp)) -gt 1e-10 -or
           $row.masks.mask -gt $e.iou -or $e.iou -gt $row.relaxed.iou -or
           $row.masks.common_misses -ne $e.miss -or $row.expanded.common_misses -ne $row.relaxed.miss){
            throw 'Wrong shared errors'
        }
    }
    $d.changeOverlap=$o
}
$sharedLand=Join-Path $PSScriptRoot '../docs/LAND_SHARED_AUDIT.json'
if($d.maskLimits -and $d.pathReader.audit -and $d.pathReview.audit -and (Test-Path -LiteralPath $sharedLand)){
    $proof=@((& $Connect -Command 'cd work/runs/maps-v1/land-overlap-25 && sha256sum plan.json audit.json checked.json ../path-reader/verified.sha256 ../path-reader/audit.json') -split '\r?\n'|Where-Object {$_})
    $a=[IO.File]::ReadAllText($sharedLand)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $sharedLand).Hash
    if($proof.Count -ne 5 -or $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$sha  audit.json" -or
       $proof[2] -ne '1c55a35675f6fe152b91b84028a818d4b8d9deca5af5009628b2d5ec24815455  checked.json' -or $sha -ne 'df7866663aa800206f9e35845b975e17e282efe4ab912123e18fa8dd118e67a9' -or
       $proof[3] -ne "$($a.reader_seal)  ../path-reader/verified.sha256" -or
       $proof[4] -ne "$($a.reader)  ../path-reader/audit.json" -or $a.reader -ne '23d132d2f7188895bcd4ea8ed3b137b1826cef85f7a0c48e931173b63c4bc407' -or
       $a.plan -ne 'f6edc12f073aa5e729e5654b4a283414a6a76c675eed1f6fe66d111da0cca5b6' -or $a.early -ne '8cc163116ac81e38b6599bfec5e0448b70905ca73ac36a15b6d3db5cb8404fbd' -or
       $a.review -ne '7a69a1af7f771cc885ee9fa2d080120221a0a2848417c9f2f06556dc4c44c5e5' -or
       $a.train -ne $d.train -or $a.val -ne $d.aligned.val -or !$a.diagnostic -or
       $a.n -ne 1000 -or $a.unique -ne 500 -or $a.groups -ne 79 -or $a.rows.Count -ne 10 -or
       $a.arms.Count -ne 25 -or ($a.arms[0..14] -join '|') -ne ($d.maskLimits.land.arms -join '|') -or
       $a.observed -ne $d.pathReview.audit.rows.local_hard.seven[0] -or
       $a.macro[0].pixel -ne $d.maskLimits.land.pixel){throw 'Unexpected 25 map protocol'}
    foreach($label in $a.labels[1..10]){
        $v=$a.rows[$label]
        $src=$d.maskLimits.land.rows[$label]
        if($v.gold -ne $src.gold -or $v.stages[0].pixel -ne $src.pixel -or
           $v.stages[2].pixel -lt $v.stages[1].pixel -or $v.stages[1].pixel -lt $src.pixel -or
           $v.stages[2].whole.mask -gt $v.stages[2].pixel -or
           ($v.distance[0]|Measure-Object -Sum).Sum -ne $v.stages[2].fn -or
           ($v.distance[1]|Measure-Object -Sum).Sum -ne $v.stages[2].fp -or
           ($v.unanimous|Measure-Object -Sum).Sum -ne $v.same){throw 'Different shared pixel counts'}
    }
    $d.sharedLand=$a
}
$nonemptyFile=Join-Path $PSScriptRoot '../docs/NONEMPTY_CHANGE_AUDIT.json'
if($d.visionKD -and (Test-Path -LiteralPath $nonemptyFile)){
    $a=[IO.File]::ReadAllText($nonemptyFile)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $nonemptyFile).Hash
    $cmd='cd work/runs/maps-v1/nonempty-change && sha256sum plan.json audit.json checked.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($sha -ne 'aa6f60b8dd9afd41afe56b2d3b60b7ff48cf37f751f8857bd972a115bc32fd52' -or
       $a.plan -ne '9737e2dc6875d2799473c29911d6f37c007d8a50d196b26e5d063f04679b0855' -or
       $a.reference -ne 'fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59' -or
       $a.train -ne $d.train -or $a.val -ne $d.scaleChange.val -or $a.sat -ne $d.scaleSegment.val -or
       $a.n -ne 22248 -or $a.threshold -ne 0.5 -or $a.small -ne 0.01 -or $a.repeats -ne 2000 -or
       $a.seed -ne 42 -or ($a.modes -join ',') -ne 'compact,keep,agree,smaller,joint_check' -or
       $a.rows.Count -ne 2 -or $a.primary -ne 'p_visual_kd joint_check vs compact' -or
       $proof.Count -ne 3 -or $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$sha  audit.json" -or
       $proof[2] -ne '6cd4d17f4cddb70e3ae175533076f60b246baa40cd9181258bf99f6b3a21df63  checked.json'){
        throw 'Wrong nonempty change summary'
    }
    foreach($i in 0,1){
        if($a.segment.seven[$i] -ne $d.visionKD.segment.seven[$i]){throw 'Different routed land comparison'}
    }
    foreach($job in 'p_visual_kd','q_visual_kd'){
        $r=$a.rows[$job]
        $old=$d.visionKD.rows[$job]
        $orig=$d.transfers[$job].rows[$job].change
        $base=$old.change
        if($r.det -ne $old.det -or $r.weights -ne $old.weights -or $a.sources[$job] -ne $d.visionKD.sources[$job] -or
           $r.modes.Count -ne 5 -or $r.actions.Count -ne 5 -or $r.modes.keep.switched -ne $r.actions.small_swap.n){
            throw 'Different nonempty checkpoint or actions'
        }
        foreach($field in $limits+@('cd','small','small_miss','tiny_miss','blank','disjoint')){
            if($r.modes.compact.change[$field] -ne $base[$field]){throw 'Changed compact control'}
        }
        $expected=@{n=22248;small=3964;empty=12603;lost=$old.vs_qwen.transition.loss[0];gained=$old.vs_qwen.transition.gain[0]}
        foreach($field in $expected.Keys){
            $count=0
            foreach($act in $r.actions.Values){$count+=$act[$field]}
            if($count -ne $expected[$field]){throw 'Different nonempty action counts'}
        }
        foreach($k in $a.modes){
            $s=$r.modes[$k]
            $c=$s.change
            if(($s.routes |Measure-Object -Sum).Sum -ne 22248 -or $s.switched -gt $r.actions.small_swap.n -or
               $c.areas.small.n -ne 3964 -or $c.blank -ne $base.blank -or $c.any_empty -ne $base.any_empty -or
               $c.disjoint+$c.blank -ne $c.small_miss -or $s.vs_compact.empty.added -or $s.vs_compact.empty.removed -or
               $c.areas.small.half-$base.areas.small.half -ne $s.localization.gained_half-$s.localization.lost_half){
                throw 'Unexpected nonempty comparison'
            }
            foreach($ref in 'vs_compact','vs_qwen'){
                $prev=if($ref -eq 'vs_compact'){$base}else{$orig}
                $v=$s[$ref]
                $safe=$true
                foreach($field in $limits){
                    if($v.fp_delta[$field] -ne $c[$field]-$prev[$field]){throw 'Different nonempty false positives'}
                    if($v.fp_delta[$field] -gt 0){$safe=$false}
                }
                if($safe -ne $v.fp_no_increase -or $c.small_miss-$prev.small_miss -ne $v.transition.loss[0]-$v.transition.gain[0]){
                    throw 'Wrong nonempty guard or miss transition'
                }
            }
        }
    }
    $d.nonemptyChange=$a
}
$interactionArchive=Join-Path $PSScriptRoot '../docs/VISION_INTERACTION_AUDIT.json'
if($d.visionRoutes -and $d.visionKD -and (Test-Path -LiteralPath $interactionArchive)){
    $a=[IO.File]::ReadAllText($interactionArchive)|ConvertFrom-Json -AsHashtable
    $sha=(Get-FileHash -LiteralPath $interactionArchive).Hash
    $cmd='cd work/runs/maps-v1/vision-interaction && sha256sum plan.json audit.json checked.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($sha -ne '3c7fb92f67d4df911903b1e08b7a1d5f52831ac16f2cb5f9f24a2e0e938a350c' -or
       $a.plan -ne '748da21c08498de5b46881c4fd7d02cf102071659392230d865e0b02fba2ad8b' -or
       $a.groups -ne 79 -or $a.n -ne 22248 -or $a.repeats -ne 2000 -or $a.seed -ne 42 -or
       $a.train -ne $d.train -or $a.sat -ne $d.scaleSegment.val -or $a.val -ne $d.scaleChange.val -or
       $a.policy -ne $d.visionKD.reference -or $a.sources.Count -ne 6 -or
       $proof.Count -ne 3 -or $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$sha  audit.json" -or
       $proof[2] -ne '0a0d8a9ee3b67a9161303897c0970b04a2169721dec9a3475eb89c8c1bf854af  checked.json'){
        throw 'Wrong training interaction summary'
    }
    foreach($prefix in 'p','q'){
        $jobs=$a.design[$prefix]
        $high=$prefix+'_visual_kd'
        $base=$d.transfers[$high].base
        $study=$a.rows[$prefix]
        if(($jobs -join ',') -ne "$base,${prefix}_both,${prefix}_vision,$high"){throw 'Wrong run order'}
        foreach($k in $jobs){
            if($k -ne $base -and $a.sources[$k] -ne $hashes[$k]){throw 'Unmatched supervision source'}
            $s=if($k -eq $base){$d.transfers[$high].rows[$k]}else{$d.transfers[$k].rows[$k]}
            $t=if($d.visionKD.rows[$k]){$d.visionKD.rows[$k]}else{$d.visionRoutes.rows[$k]}
            foreach($field in $limits+@('cd','small','small_miss','tiny_miss','passed')){
                if($s.change[$field] -ne $study.single.scores[$k][$field] -or
                   $t.change[$field] -ne $study.compact.scores[$k][$field]){throw 'Different four-run scores'}
            }
        }
        $before=$d.transfers[$jobs[1]].effects
        $after=$d.transferControls[$high][$jobs[2]].effects
        foreach($view in 'satellite','satellite_alt','single','compact'){
            $fields=if($view.StartsWith('satellite')){'macro','edge'}else{'all','small','large'}
            $key=if($view -eq 'single'){'change'}else{$view}
            foreach($f in $fields){
                $r=$study[$view][$f]
                if($r.low.Count -ne 3 -or $r.high.Count -ne 3 -or $r.interaction.Count -ne 3 -or
                   [Math]::Abs($r.interaction[0]-($r.high[0]-$r.low[0])) -gt 1e-9){throw 'Missing paired draw'}
                if($view -ne 'compact'){
                    foreach($i in 0..2){
                        if([Math]::Abs($r.low[$i]-$before[$key][$f][$i]) -gt 1e-9 -or
                           [Math]::Abs($r.high[$i]-$after[$key][$f][$i]) -gt 1e-9){throw 'Mismatched paired interval'}
                    }
                }
            }
        }
    }
    $d.visionInteraction=$a
}
if($d.autoExperts -and $d.changeExpert.audit){
    $decisionPlans=@{rgb_vae='2862fd8c15dd8e54b60e377071e7e9331ed9fba343e99a39e18d651cce0044a3'
                     match='394ef8da19c1fcc2d33c718ab69c7bb8ad680776d8c58a2d9680adbda4da15cc'}
    foreach($model in 'rgb_vae','match'){
        $archive=Join-Path $PSScriptRoot ("../docs/DECISION_"+$model.ToUpperInvariant()+"_AUDIT.json")
        if(!(Test-Path -LiteralPath $archive)){continue}
        $expected=$pairHash
        if($model -eq 'match'){
            $prior=Join-Path $PSScriptRoot '../docs/TEMPORAL_FUSION_AUDIT.json'
            if(!(Test-Path -LiteralPath $prior)){continue}
            $expected=(Get-FileHash -LiteralPath $prior).Hash
        }
        $proof=@((& $Connect -Command "cd work/runs/maps-v1/decision-$model && sha256sum -c --status verified.sha256 && sha256sum plan.json audit.json") -split '\r?\n'|Where-Object {$_})
        $doc=[IO.File]::ReadAllText($archive)|ConvertFrom-Json -AsHashtable
        if($proof.Count -ne 2 -or $proof[0] -ne "$($decisionPlans[$model])  plan.json" -or
           $proof[1] -ne "$((Get-FileHash -LiteralPath $archive).Hash)  audit.json" -or $doc.plan -ne $decisionPlans[$model] -or
           $doc.n -ne 22248 -or $doc.val -ne $d.scaleChange.val -or $doc.train -ne $d.train -or
           $doc.source -ne $expected -or $doc.base -ne $autoDigest -or $doc.reviewer -cne $model -or
           $doc.rows.Count -ne 3){throw 'Unverified change review'}
        foreach($job in 'q_all','p_all','q_change'){
            $ctrl=$d.autoExperts.rows[$job]
            $ref=$d.transfers[$job].rows[$job].change
            $variants=$doc.rows[$job]
            if($variants.Count -ne 3 -or $variants.clear.shrink -ne 0 -or $variants.shrink.clear -ne 0 -or
               $variants.both.clear -ne $variants.clear.clear -or $variants.both.shrink -ne $variants.shrink.shrink){
                throw 'Change decisions overlap'
            }
            foreach($action in 'clear','shrink','both'){
                $row=$variants[$action]
                if($row.retained -ne $row.clear+$row.shrink -or $row.clear -gt $ctrl.cleared -or
                   $row.shrink -gt $ctrl.selected-$ctrl.cleared -or $row.vs_control.empty.removed -ne 0 -or
                   $row.vs_qwen.empty.added -ne 0){throw 'Invalid protected set'}
                Test-ChangeComparison $row $ctrl.change $ref $d.joint.tiles $limits
            }
            foreach($field in ($limits+@('small_miss','tiny_miss'))){
                if($variants.clear.change[$field]+$variants.shrink.change[$field] -ne
                   $ctrl.change[$field]+$variants.both.change[$field]){throw 'Disjoint decisions do not add up'}
            }
        }
        if(!$d.decisionReview){$d.decisionReview=@{}}
        $d.decisionReview[$model]=$doc.rows
    }
}
if($d.visionKD){
    $place=Join-Path $Dir 'private-visual-kd-gallery.json'
    $planId='f58cc0a55cf751bfb2611053435e565fa7980122b9ec87988221a999c86e007d'
    $digest='4f490d76706b743e3718300592dcd3f9b736b2ba9eff0ac914d0a85a9c735d7c'
    $cmd='cd work/runs/maps-v1/visual-kd-gallery && sha256sum plan.json private-gallery.json checked.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($proof.Count -ne 3 -or $proof[0] -ne "$planId  plan.json" -or $proof[1] -ne "$digest  private-gallery.json" -or
       $proof[2] -ne 'bd59a68aaa18c0f4f1bf7acc90e25817c418bda1864a105e3d0eddf2605e8c05  checked.json'){throw 'Unverified CLI predictions'}
    if(!(Test-Path -LiteralPath $place) -or (Get-FileHash -LiteralPath $place).Hash -ne $digest){
        $tmp="$place.$PID.tmp"
        try {
            & $Connect -Download 'work/runs/maps-v1/visual-kd-gallery/private-gallery.json' -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $digest){throw 'Changed CLI gallery'}
            [IO.File]::Move($tmp,$place,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $photos=[IO.File]::ReadAllText($place)|ConvertFrom-Json -AsHashtable
    $ref=$d.visionKD.rows.p_visual_kd
    if($photos.plan -ne $planId -or $photos.base -ne 'fd78d947cb26b8e113bc38cc35d4cfef6fb00bd873a15553c5aaa99631dcaa59' -or
       $photos.weights -ne $ref.weights -or $photos['items'].Count -ne 6){throw 'Different visual KD model'}
    $kinds='recovered','cleared','displaced','half_gain','half_loss','empty_fixed'
    $totals=46,54,92,298,61,310
    if($totals[0] -ne $ref.vs_qwen.transition.gain[0] -or $totals[1]+$totals[2] -ne $ref.vs_qwen.transition.loss[0] -or
       $totals[3]-$totals[4] -ne $ref.change.areas.small.half-$d.transfers.p_visual_kd.rows.p_visual_kd.change.areas.small.half -or
       $totals[5] -ne $ref.vs_qwen.empty.removed){throw 'Different 4B route transitions'}
    foreach($i in 0..5){
        $e=$photos['items'][$i]
        if($e.kind -cne $kinds[$i] -or $e.total -ne $totals[$i] -or $e.images.Count -ne 2 -or
           $e.masks.Count -ne 2 -or $e.errors.Count -ne 2 -or $e.counts.Count -ne 2 -or $e.frozen.Count -ne 2 -or
           $e.chosen -notin 0,1,2 -or $e.branch -notin 1,2 -or !$e.prompt -or $e.side -notin 512,1024){
            throw 'Wrong visual KD sample'
        }
        foreach($src in ($e.images+$e.masks+$e.errors+@($e.truth))){
            if($src -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Wrong CLI preview'}
        }
        foreach($v in ($e.counts+$e.frozen)){
            if($v.Count -ne 5 -or $v[4] -ne $e.side*$e.side -or $v[0]+$v[2] -ne $v[3] -or
               $v[3] -ne $e.frozen[0][3] -or $v[3]*100 -gt $v[4] -or ($v[3] -eq 0) -ne ($i -eq 5)){
                throw 'Different sample or truth'
            }
        }
        foreach($kind in 'counts','frozen'){
            $start,$end=$e[$kind]
            $ok=switch($i){
                0 {($start[0] -eq 0 -and $end[0] -gt 0)}
                1 {($start[0] -gt 0 -and $end[0]+$end[1] -eq 0)}
                2 {($start[0] -gt 0 -and $end[0] -eq 0 -and $end[1] -gt 0)}
                3 {($start[0] -lt $start[1]+$start[2] -and $end[0] -ge $end[1]+$end[2])}
                4 {($start[0] -ge $start[1]+$start[2] -and $end[0] -lt $end[1]+$end[2])}
                5 {($start[1] -gt 0 -and $end[1] -eq 0)}
            }
            if(($kind -eq 'frozen' -and !$ok) -or ($kind -eq 'counts' -and $ok -ne $e.same_outcome)){
                throw 'Unexpected CLI transition'
            }
        }
    }
    $d.visualCases=$photos['items']
}
if($d.autoCompact){
    $place=Join-Path $Dir 'private-compact-gallery.json'
    $digest='9022fb3a7418fe56d24b41fbace05696549481ea935753a6f44d853f2a31e56c'
    $planId='28ba73db4a8bb6f450b06162d18bb86abb023bffdc73542723444d389910b49e'
    if(!(Test-Path -LiteralPath $place) -or (Get-FileHash -LiteralPath $place).Hash -ne $digest){
        $tmp="$place.$PID.tmp"
        try {
            & $Connect -Download 'work/runs/maps-v1/compact-gallery/private-gallery.json' -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $digest){throw 'Different compact gallery'}
            [IO.File]::Move($tmp,$place,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $photos=[IO.File]::ReadAllText($place)|ConvertFrom-Json -AsHashtable
    if($photos.plan -ne $planId -or $photos.base -ne $d.autoCompact.plan.study -or
       $photos.weights -ne $d.autoCompact.rows.p_all.weights -or $photos['items'].Count -ne 4){
        throw 'Unverified compact pictures'
    }
    $kinds='large_gain','large_loss','small_gain','small_loss'
    $totals=109,114,40,11
    foreach($i in 0..3){
        $e=$photos['items'][$i]
        if($e.kind -cne $kinds[$i] -or $e.total -ne $totals[$i] -or $e.images.Count -ne 2 -or
           $e.masks.Count -ne 2 -or $e.errors.Count -ne 2 -or $e.counts.Count -ne 2 -or
           !$e.prompt -or $e.side -ne 512){throw 'Wrong compact examples'}
        foreach($src in ($e.images+$e.masks+$e.errors+@($e.truth))){
            if($src -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Invalid compact preview'}
        }
        foreach($j in 0,1){
            $v=$e.counts[$j]
            if($v.Count -ne 5 -or $v[4] -ne 262144 -or $v[0]+$v[2] -ne $v[3] -or $v[3] -le 0 -or
               $v[3] -ne $e.counts[0][3] -or ($v[3]*100 -le $v[4]) -ne ($i -ge 2) -or
               ($v[0] -ge $v[1]+$v[2]) -ne (($i+$j)%2 -eq 1)){throw 'Different paired IoU direction'}
        }
    }
    $d.compactExamples=$photos['items']
}
if($d.autoFusion){
    $place=Join-Path $Dir 'private-fusion-gallery.json'
    $digest='83be8e0aca31bfc9cf10e8114ad353bd191f5f679e78fa54e74254dbd8d33915'
    $planId='84c405f243f935836a6006f7e5d399b2cd5c290d56b4dbcdde1f9c9def77bf7f'
    if(!(Test-Path -LiteralPath $place) -or (Get-FileHash -LiteralPath $place).Hash -ne $digest){
        $tmp="$place.$PID.tmp"
        try {
            & $Connect -Download 'work/runs/maps-v1/fusion-gallery/private-gallery.json' -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $digest){throw 'Different change photos'}
            [IO.File]::Move($tmp,$place,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $photos=[IO.File]::ReadAllText($place)|ConvertFrom-Json -AsHashtable
    if($photos.plan -ne $planId -or $photos.base -ne '1f62699e91646da3f402f8b2d9ecd73bb29a17083312250b82e79299cbf68eca' -or
       $photos.weights -ne $d.autoFusion.rows.q_land.weights -or $photos['items'].Count -ne 4){
        throw 'Unverified fusion gallery'
    }
    $kinds='large_gain','large_loss','small_gain','small_loss'
    $totals=771,284,49,103
    foreach($i in 0..3){
        $e=$photos['items'][$i]
        if($e.kind -cne $kinds[$i] -or $e.total -ne $totals[$i] -or $e.images.Count -ne 2 -or
           $e.masks.Count -ne 2 -or $e.errors.Count -ne 2 -or $e.counts.Count -ne 2 -or
           $e.reference.Count -ne 2 -or !$e.prompt -or !$e.used){throw 'Wrong fusion example order'}
        foreach($src in ($e.images+$e.masks+$e.errors+@($e.truth))){
            if($src -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Invalid preview'}
        }
        foreach($v in ($e.counts+$e.reference)){
            if($v.Count -ne 5 -or $v[4] -ne 262144 -or $v[0]+$v[2] -ne $v[3] -or
               $v[3] -ne $e.reference[0][3]){throw 'Invalid fusion pixel counts'}
        }
        if(($e.reference[1] -join ',') -ne ($e.counts[1] -join ',')){throw 'Changed expert mask counts'}
    }
    $d.fusionExamples=$photos['items']
}
if($d.decisionReview.rgb_vae){
    $place=Join-Path $Dir 'private-decision-gallery.json'
    $digest='f0807360aeb8b696975dcb7b074f19cd2746c093ecd442dd740b2dc5061f5c1b'
    $planId='6f435813752b2071392dc72148a173f3db675f4532fc6441f97bff099c347637'
    if(!(Test-Path -LiteralPath $place) -or (Get-FileHash -LiteralPath $place).Hash -ne $digest){
        $tmp="$place.$PID.tmp"
        try {
            & $Connect -Download 'work/runs/maps-v1/decision-gallery/private-gallery.json' -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $digest){throw 'Changed private examples'}
            [IO.File]::Move($tmp,$place,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    $examples=[IO.File]::ReadAllText($place)|ConvertFrom-Json -AsHashtable
    if($examples.plan -ne $planId -or $examples.base -ne '8b8b4954f3e489b6debfb11ff84b43ca13221ea471594cef1094981b36334d21' -or
       $examples.weights -ne $d.transfers.q_all.rows.q_all.weights -or $examples['items'].Count -ne 4){
        throw 'Wrong source for private decisions'
    }
    $kinds='clear','shrink','false_alarm','lost'
    foreach($i in 0..3){
        $e=$examples['items'][$i]
        if($e.kind -cne $kinds[$i] -or $e.images.Count -ne 2 -or $e.masks.Count -ne 3 -or
           $e.errors.Count -ne 2 -or $e.counts.Count -ne 3 -or !$e.prompt){throw 'Wrong gallery order'}
        foreach($src in ($e.images+$e.masks+$e.errors+@($e.truth))){
            if($src -cnotmatch '^data:image/png;base64,iVBORw0KGgo'){throw 'Invalid private preview'}
        }
        foreach($v in $e.counts){
            if($v.Count -ne 5 -or $v[4] -ne 262144 -or $v[0]+$v[2] -ne $v[3] -or
               $v[3] -ne $e.counts[0][3]){throw 'Inconsistent mask grid'}
        }
    }
    $d.decisionExamples=$examples['items']
}
$extra=@((& $Connect -Command @'
root=work/runs/land-transfer-v1
test -s "$root/ready.json" || exit 0
sha256sum "$root/ready.json"
for g in 0 1;do
    state=waiting
    if test -s "$root/lane$g.state";then state=$(cat "$root/lane$g.state");fi
    if [[ "$state" == waiting || "$state" == running ]] && test -f "logs/land-transfer-$g.lock" && flock -n "logs/land-transfer-$g.lock" true;then state=inactive;fi
    echo "$state"
done
for k in q_land_sam q_land_sam_strong q_land_strong q_land_light;do
    if test -s "$root/$k.state";then cat "$root/$k.state";else echo pending;fi
done
for k in q_land_sam q_land_sam_strong q_land_strong q_land_light;do
    step=0
    if test -e "$root/$k.train.done";then
        step=6792
    elif test -s "$root/$k.train.log";then
        step=$(tail -n 32 "$root/$k.train.log" | awk -F"'" '/global_step\/max_steps/{for(i=1;i<NF-1;i++)if($i=="global_step/max_steps" && $(i+2)~/^[0-9]+\/6792$/){split($(i+2),a,"/");n=a[1]}}END{print n+0}')
    fi
    echo "$step"
done
TZ=Asia/Shanghai date '+%m-%d %H:%M'
'@) -split '\r?\n'|Where-Object {$_})
if($extra.Count){
    if($extra.Count -ne 12 -or $extra[11] -notmatch '^\d\d-\d\d \d\d:\d\d$' -or $extra[0] -ne 'ac27a70fe145ba68da0a600f6e6ff55f145981e0eec81f1f6f49be94c0298e88  work/runs/land-transfer-v1/ready.json' -or
       @($extra[1..6]|Where-Object {$_ -cnotmatch '^[a-z-]+$'}).Count){throw 'Unexpected land transfer status'}
    if(@($extra[7..10]|Where-Object {$_ -cnotmatch '^[0-9]{1,4}$' -or [int]$_ -gt 6792}).Count){throw 'Invalid training progress'}
    $d.reserve=@{lanes=$extra[1..2];jobs=$extra[3..6];steps=[int[]]$extra[7..10];sampled=$extra[11]}
}
$live=@((& $Connect -Command @'
root=work/runs/evidence-v1
test -s "$root/ready.json" || exit 0
sha256sum "$root/ready.json"
for g in 0 1;do
    state=waiting
    if test -s "$root/lane$g.state";then state=$(cat "$root/lane$g.state");fi
    if [[ "$state" == waiting || "$state" == running ]] && test -f "logs/evidence-$g.lock" && flock -n "logs/evidence-$g.lock" true;then state=inactive;fi
    echo "$state"
done
for k in rgb_aligned rgb_context;do
    if test -s "$root/$k.state";then cat "$root/$k.state";else echo pending;fi
done
for k in rgb_aligned rgb_context;do
    step=0
    if test -e "$root/$k.train.done";then
        step=6792
    elif test -s "$root/$k.train.log";then
        step=$(tail -n 32 "$root/$k.train.log" | awk -F"'" '/global_step\/max_steps/{for(i=1;i<NF-1;i++)if($i=="global_step/max_steps" && $(i+2)~/^[0-9]+\/6792$/){split($(i+2),a,"/");n=a[1]}}END{print n+0}')
    fi
    echo "$step"
done
for g in 0 1;do
    if test -e "$root/lane$g.finished";then
        if [[ "$g" == 0 ]];then k=rgb_aligned;else k=rgb_context;fi
        sha256sum "work/runs/maps-v1/evidence-audit/$k.json" | cut -d' ' -f1
    else echo pending;fi
done
for k in q_land_strong q_land_sam;do
    path="work/runs/maps-v1/land-transfer-audit/$k.json"
    if test -s "$path";then sha256sum "$path" | cut -d' ' -f1;else echo pending;fi
done
TZ=Asia/Shanghai date '+%m-%d %H:%M'
for g in 0 1;do
    info=$(nvidia-smi -i "$g" --query-gpu=temperature.gpu,fan.speed,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown --format=csv,noheader,nounits 2>/dev/null|tr -d ' ')
    if [[ "$info" =~ ^[0-9]+,[0-9]+,(Active|NotActive),(Active|NotActive)$ ]];then echo "$info";else echo unavailable;fi
done
'@) -split '\r?\n'|Where-Object {$_})
if($live.Count){
    $ready='bd5b9527904b8392ee7fd0061a919f3c6e68c26d34c1deb1e7cb0b4411594420'
    if($live.Count -ne 14 -or $live[0] -cne "$ready  work/runs/evidence-v1/ready.json" -or
       $live[11] -cnotmatch '^\d\d-\d\d \d\d:\d\d$' -or
       @($live[1..4]|Where-Object {$_ -cnotmatch '^[a-z-]+$'}).Count -or
       @($live[5..6]|Where-Object {$_ -cnotmatch '^\d{1,4}$' -or [int]$_ -gt 6792}).Count -or
       @($live[7..10]|Where-Object {$_ -cnotmatch '^([a-f0-9]{64}|pending)$'}).Count){throw 'Unexpected decoder queue'}
    $d.rgbStudy=@{lanes=$live[1..2];jobs=$live[3..4];steps=[int[]]$live[5..6];sampled=$live[11];reports=@{};thermal=$live[12..13]}
    $fields='any_empty','medium_empty','large_empty','empty_fp','small_fp','fp'
    $archive='LAND_STRONG_AUDIT.json','LAND_SAM_TRANSFER_AUDIT.json'
    for($i=0;$i -lt 4;$i++){
        $hash=$live[7+$i]
        if($hash -eq 'pending'){continue}
        $key=@('rgb_aligned','rgb_context','q_land_strong','q_land_sam')[$i]
        if($i -lt 2){
            $control='q_visual_all'
            $planHash=$ready
            if($live[$i+1] -ne 'complete' -or $live[$i+3] -ne 'complete'){throw 'Incomplete decoder validation'}
            $reportFile=Join-Path $Dir "$key-audit.json"
            if(!(Test-Path -LiteralPath $reportFile) -or (Get-FileHash -LiteralPath $reportFile).Hash -ne $hash){
                $tmp="$reportFile.$PID.tmp"
                try{
                    & $Connect -Download "work/runs/maps-v1/evidence-audit/$key.json" -Destination $tmp
                    if((Get-FileHash -LiteralPath $tmp).Hash -ne $hash){throw 'Changed decoder report'}
                    [IO.File]::Move($tmp,$reportFile,$true)
                }finally{
                    if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
                }
            }
        }else{
            $control='q_land'
            $planHash='ac27a70fe145ba68da0a600f6e6ff55f145981e0eec81f1f6f49be94c0298e88'
            $reportFile=Join-Path $PSScriptRoot ("../docs/"+$archive[$i-2])
            if(!(Test-Path -LiteralPath $reportFile)){continue}
        }
        $report=[IO.File]::ReadAllText($reportFile)|ConvertFrom-Json -AsHashtable
        $origin=Join-Path $PSScriptRoot "../docs/TRANSFER_AUDITS/$control.json"
        $before=$d.transfers[$control].rows[$control]
        $after=$report.rows[$key]
        if((Get-FileHash -LiteralPath $reportFile).Hash -ne $hash -or $report.job -cne $key -or
           $report.source -ne (Get-FileHash -LiteralPath $origin).Hash -or $report.control -ne $control -or
           !$before -or $report.rows[$control].weights -ne $before.weights -or $report.ready -ne $planHash -or
           ($i -lt 2 -and $report.mode -ne $i+1) -or $report.steps -ne 6792 -or $report.groups -ne 79 -or
           $report.train -ne $d.train -or $report.sat -ne $d.scaleSegment.val -or $report.cd -ne $d.scaleChange.val -or
           $report.n -ne 22248 -or $after.satellite.n -ne 1000 -or $after.detector.n -ne 2784 -or
           ($after.detector.tp+$after.detector.fn) -ne 3736){throw 'Different decoder comparison'}
        $cmp=$report.effects.change
        Test-ChangeComparison @{change=$after.change;vs_control=$cmp;vs_qwen=$cmp} $before.change $before.change $d.joint.tiles $fields
        foreach($view in 'satellite','satellite_alt'){
            if([Math]::Abs(100*($after[$view].seven[0]-$before[$view].seven[0])-$report.effects[$view].macro[0]) -gt 1e-8 -or
               [Math]::Abs(100*($after[$view].seven[1]-$before[$view].seven[1])-$report.effects[$view].edge[0]) -gt 1e-8){
                throw 'Incorrect segmentation delta'
            }
        }
        $d.rgbStudy.reports[$key]=@{row=$after;effects=$report.effects}
    }
}
$zoneArchive=Join-Path $PSScriptRoot '../docs/LAND_ZONE_AUDIT.json'
if($d.landContext.audit -and $d.paletteGuide.audit -and (Test-Path -LiteralPath $zoneArchive)){
    $h=(Get-FileHash -LiteralPath $zoneArchive).Hash
    $z=[IO.File]::ReadAllText($zoneArchive)|ConvertFrom-Json -AsHashtable
    $cmd='cd work/runs/maps-v1/land-zone-audit && sha256sum plan.json audit.json checked.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    if($h -ne '50d3c5065a06ebc97bce9421d479c4a142568e3650e7d976b9677feef6a3acd7' -or
       $z.plan -ne '4af27af4bb6fec8478204313f597fca601cb442406b5470c408e3e1ab48ac09d' -or
       $proof.Count -ne 3 -or $proof[0] -ne "$($z.plan)  plan.json" -or $proof[1] -ne "$h  audit.json" -or
       $proof[2] -ne '6920ccfb2a1b5929d2b925be9286657b6d250f8d9cd61653cdee50473cab28fd  checked.json' -or
       $z.n -ne 500 -or $z.train -ne $d.train -or $z.val -ne $d.aligned.val -or
       $z.rows.Count -ne 5 -or ($z.labels -join ',') -ne ($d.landContext.audit.labels -join ',')){
        throw 'Unverified map regions'
    }
    $sizes=@{band=17081964;interior=113836088;incomplete=45069}
    foreach($name in 'to_center','cell_only','region_pool','region_area','center_sharp'){
        $ref=if($name -eq 'center_sharp'){$d.paletteGuide.audit.rows[$name]}else{$d.landContext.audit.rows[$name]}
        $v=$z.rows[$name]
        foreach($zone in $sizes.Keys){
            $x=$v[$zone]
            if($x.valid -ne $sizes[$zone] -or $x.errors -ne $z.rows.to_center[$zone].errors-$x.fixed+$x.hurt){
                throw 'Wrong spatial counts'
            }
        }
        foreach($i in 0..10){
            foreach($j in 0..10){
                if($v.band.matrix[$i][$j]+$v.interior.matrix[$i][$j]+$v.incomplete.matrix[$i][$j] -ne
                   $ref.matrix[$i][$j]){throw 'Different regional confusion matrix'}
            }
        }
    }
    $d.landZones=$z
}
$lineReviewFile=Join-Path $PSScriptRoot '../docs/MAP_LINES_AUDIT.json'
if($d.paletteReview -and $d.landZones -and (Test-Path -LiteralPath $lineReviewFile)){
    $cmd='cd work/runs/maps-v1/map-lines && test "$(wc -l < verified.sha256)" -eq 5 && sha256sum -c --status verified.sha256 && sha256sum plan.json index.json scores.json audit.json private-gallery.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    $a=[IO.File]::ReadAllText($lineReviewFile)|ConvertFrom-Json -AsHashtable
    $digest=(Get-FileHash -LiteralPath $lineReviewFile).Hash
    if($proof.Count -ne 5 -or $a.plan -ne 'e4ad730114949a2e09685aacd03fc5f3297f5b5f4d0207f5d7a4020e7eb834f5' -or
       $digest -ne '437452249f758c88bd21b44d789ddc38b12410dfdc2944aa23c4d2d43dbcf404' -or $a.train -ne $d.train -or $a.val -ne $d.aligned.val -or
       $a.reference -ne (Get-FileHash -LiteralPath $reviewFile).Hash -or
       $a.zones -ne (Get-FileHash -LiteralPath $zoneArchive).Hash -or
       $a.unique -ne 500 -or $a.n -ne 1000 -or $a.groups -ne 79 -or
       $a.effects.Count -ne 10 -or $a.rows.Count -ne 8 -or $a.edits.Count -ne 4 -or
       $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$($a.index)  index.json" -or
       $proof[2] -ne "$($a.scores)  scores.json" -or $proof[3] -ne "$digest  audit.json" -or
       $proof[4] -ne "$($a.gallery)  private-gallery.json"){throw 'Changed frozen line review'}
    foreach($k in 'to_center','to_center_boundary','center_sharp','guard_center_sharp'){
        foreach($j in 0,1){
            if($a.rows[$k].seven[$j] -ne $d.paletteReview.rows[$k].seven[$j]){throw 'Different palette control'}
        }
    }
    $design=@{trace_raw='center_sharp';trace_auto='to_center_boundary';trace_guard='guard_center_sharp';thin_guard='guard_center_sharp'}
    foreach($k in $design.Keys){
        $base=$design[$k]
        $edits=$a.edits[$k]
        $delta=0
        foreach($i in 0..10){$delta+=$a.rows[$k].matrix[$i][$i]-$a.rows[$base].matrix[$i][$i]}
        if($edits.fixed-$edits.hurt -ne $delta -or $edits.near -gt $edits.changed -or
           $edits.fixed+$edits.hurt -gt $edits.changed -or !$a.effects["$k − $base"] -or
           !$a.effects["$k − to_center"]){throw 'Different line edit counts'}
    }
    foreach($name in $a.band.Keys){
        if($a.band[$name].n -ne 17081964 -or $a.band[$name].roads -ne 1205076){throw 'Changed boundary mask'}
    }
    Import-VerifiedMapGallery 'map-lines' $a.gallery $a.scores @('trace_raw','trace_auto','trace_guard','thin_guard')
    $d.mapLines=$a
}
$distanceFile=Join-Path $PSScriptRoot '../docs/LAND_ERROR_DISTANCE_AUDIT.json'
if($d.paletteReview -and $d.landContrast.audit -and (Test-Path -LiteralPath $distanceFile)){
    $cmd='cd work/runs/maps-v1/land-error-distance && sha256sum plan.json audit.json && base64 -w0 checked.json'
    $proof=@((& $Connect -Command $cmd) -split '\r?\n'|Where-Object {$_})
    $a=[IO.File]::ReadAllText($distanceFile)|ConvertFrom-Json -AsHashtable
    $digest=(Get-FileHash -LiteralPath $distanceFile).Hash
    $contrastFile=Join-Path $PSScriptRoot '../docs/LAND_CONTRAST_AUDIT.json'
    $expected='to_center','center_sharp','to_center_boundary','line_native','line_thin','line_mass','line_pair'
    if($proof.Count -ne 3 -or $a.plan -ne '7d61db06999be6160a2d60ecd93d6ab18f8d39e811e449aad20641757da0bf63' -or $digest -ne '817c4a7d60666cbd9715fe47d3ff098f0131ec3de6eaf8718f519b9550c6807a' -or
       $a.train -ne $d.train -or $a.val -ne $d.aligned.val -or
       $a.contrast -ne (Get-FileHash -LiteralPath $contrastFile).Hash -or
       $a.palette -ne (Get-FileHash -LiteralPath $reviewFile).Hash -or
       $a.n -ne 1000 -or $a.groups -ne 79 -or $a.unique -ne 500 -or
       $a.rows.Count -ne 7 -or ($a.arms -join ',') -ne ($expected -join ',') -or
       ($a.radii -join ',') -ne '2,8' -or ($a.labels -join ',') -ne ($d.paletteReview.labels -join ',') -or
       $proof[0] -ne "$($a.plan)  plan.json" -or $proof[1] -ne "$digest  audit.json"){
        throw 'Changed same-class distance analysis'
    }
    $stamp=ConvertFrom-MapPanelPayload $proof[2]
    if($stamp.plan -ne $a.plan -or $stamp.sha -ne $digest){throw 'Missing distance replay'}
    foreach($arm in $expected){
        $ref=if($arm.StartsWith('line_')){$d.landContrast.audit.rows[$arm]}else{$d.paletteReview.rows[$arm]}
        $m=$a.rows[$arm]
        $mean=@(0.0,0.0,0.0)
        foreach($i in 1..10){
            $label=$a.labels[$i]
            $v=$m.classes[$label]
            $c=$ref.counts[$label]
            if($c.n -ne 100 -or $c.empty -ne 20 -or $c.tp -ne $v.tp -or $c.empty_fp -ne $v.fp[3] -or
               $v.fp.Count -ne 4 -or $v.fn.Count -ne 4 -or $c.fp -ne ($v.fp|Measure-Object -Sum).Sum -or
               $c.fn -ne ($v.fn|Measure-Object -Sum).Sum){throw 'Changed distance counts'}
            $hit=$c.tp
            $union=$c.tp+$c.fp+$c.fn
            foreach($j in 0..2){
                if($j -gt 0){$hit+=$v.fn[$j-1];$union-=$v.fp[$j-1]}
                $field=@('iou','oracle2','oracle8')[$j]
                if([math]::Abs($v[$field]-$hit/$union) -gt 1e-10){throw 'Inconsistent error accounting'}
                if($i -le 7){$mean[$j]+=$hit/$union/7}
            }
        }
        foreach($j in 0..2){
            $field=@('iou','oracle2','oracle8')[$j]
            if([math]::Abs($m.seven[$field]-$mean[$j]) -gt 1e-10){throw 'Incorrect distance average'}
        }
    }
    $d.landErrorDistance=$a
}
$refinement=& (Join-Path $PSScriptRoot 'Sync-Refinement.ps1') -Connect $Connect -Dir $Dir
if($refinement){$d.refinement=$refinement}
$geo=& (Join-Path $PSScriptRoot 'Sync-Refinement.ps1') -Connect $Connect -Dir $Dir -Geo
$jointStudy=& (Join-Path $PSScriptRoot 'Sync-Joint.ps1') -Connect $Connect -Geo $geo
if($jointStudy){$d.jointStudy=$jointStudy}
$generation=& (Join-Path $PSScriptRoot 'Sync-Generation.ps1') -Connect $Connect -Joint $jointStudy
if($generation){$d.generation=$generation}
$raster=& (Join-Path $PSScriptRoot 'Sync-Raster.ps1') -Connect $Connect -Dir $Dir
if($raster){$d.raster=$raster}
$carto=& (Join-Path $PSScriptRoot 'Sync-Carto.ps1') -Connect $Connect -Dir $Dir
if($carto){$d.carto=$carto}
$holiday=& (Join-Path $PSScriptRoot 'Sync-Holiday.ps1') -Connect $Connect
if($holiday){$d.holiday=$holiday}
if($geo){
    $d.geo=$geo
    try{
        $d.geo.cases=@(& (Join-Path $PSScriptRoot 'Sync-GeoExamples.ps1') -Connect $Connect -Dir $Dir -Baseline $refinement.reports.map_3ep.row -Geo $geo -Joint $jointStudy -Generation $generation)
    }catch{
        # A missing private file should not hide the training status or verified scores.
        $d.geo.cases=@()
        $d.geo.done=$false
        Write-Warning "Geo gallery not ready at line $($_.InvocationInfo.ScriptLineNumber)."
    }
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
$slot='<section id="mpRaster" hidden>'
$geometry=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'carto_panel.html'))
$winter=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'holiday_panel.html'))
$view=$view.Replace($slot,($winter+$geometry+$slot))
$completed=$d.done -and (!$d.rgbStudy -or ($d.rgbStudy.reports.rgb_aligned -and $d.rgbStudy.reports.rgb_context)) -and (!$refinement -or $refinement.done) -and (!$geo -or $geo.done)
$completed=$completed -and (!$jointStudy -or $jointStudy.done) -and (!$generation -or $generation.done) -and (!$raster -or $raster.done) -and (!$carto -or $carto.done) -and (!$holiday -or $holiday.done)
return $view.Replace('__MAP_DATA__',$raw.Replace('<','\u003c')).Replace('__MAP_EXAMPLES__',$gallery.Replace('<','\u003c')).Replace('__MAP_STATUS__',$(if($completed){'done'}else{'running'}))
