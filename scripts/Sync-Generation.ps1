# Local, read-only viewer for the continuation from the expanded DINOv3 parent.
param([string]$Connect,$Joint,$Original)
$ErrorActionPreference='Stop'
$root=if($Original){'flow-v1'}else{'generation-v1'}
$raw=(& $Connect -Command ('p=work/runs/'+$root+'/status.json; if [[ -s "$p" ]];then base64 -w0 "$p";fi')) -join ''
if(!$raw){return}
$g=[Text.UTF8Encoding]::new($false,$true).GetString([Convert]::FromBase64String($raw))|ConvertFrom-Json -AsHashtable
$pin='615f1f99598d5fbda8aec7ddf691be325296bd20badf568ce13abd68935d0e93'
$parent=$Joint.reports.expanded.row
$keys='continued','combined','draw','direct','thaw','deep','native','mined'
$pairs=10
if($Original){
    $keys='flow','feedback'
    $pin='3dc8a81e62f4bd520b50b1c0c0f588262095f4dac17d88ddc405b7731ccdadda'
    $pairs=5
}
if(!$parent -or $g.plan -cne $pin -or $g.reference -cne $parent.weights -or $g.progress.Count -ne $keys.Count -or
    $g.lanes.Count -ne 2 -or @($g.reports.Keys|Where-Object {$_ -cnotin $keys}).Count){throw 'Unknown generation study'}
function Test-GenerationPair($a,$b,$e){
    $c=$e.change
    if(!$a -or !$b -or !$c -or $a.change.small_miss+$c.transition.loss[0]-$c.transition.gain[0] -ne $b.change.small_miss -or
        $a.change.any_empty+$c.empty.added-$c.empty.removed -ne $b.change.any_empty -or
        $a.change.empty_fp+$c.fp_delta.empty_fp -ne $b.change.empty_fp -or
        $a.change.large_empty+$c.fp_delta.large_empty -ne $b.change.large_empty){throw 'Inconsistent change pairs'}
}
for($i=0;$i -lt $keys.Count;$i++){
    $k=$keys[$i]
    $p=$g.progress[$k]
    if(!$p -or $p.gpu -ne ($i%2) -or $p.total -ne 9792 -or $p.step -lt 0 -or $p.step -gt $p.total){throw 'Wrong schedule'}
    $r=$g.reports[$k]
    if(!$r){continue}
    $b=$r.row
    if($r.job -cne $k -or $r.control -cne 'expanded' -or $r.plan -cne $pin -or $r.weights.expanded -cne $g.reference -or
       $b.weights -cne $r.weights[$k] -or $b.change.areas.small.n -ne 3964 -or $b.change.areas.large.n -ne 5681 -or
       $b.satellite.n -ne 1000 -or $b.satellite_alt.n -ne 1000 -or $b.detector.n -ne 2784 -or
       $p.state -ne 'complete' -or $p.step -ne 9792){throw 'Wrong generation comparison'}
    Test-GenerationPair $parent $b $r.effects
}
foreach($pair in $g.comparisons.Values){
    $left=$g.reports[$pair.left]
    if($Original -and $pair.left -in 'draw','direct'){$left=$Original.reports[$pair.left]}
    Test-GenerationPair $left.row $g.reports[$pair.right].row $pair.effects
}
if($g.done -and ($g.reports.Count -ne $keys.Count -or $g.comparisons.Count -ne $pairs)){throw 'Incomplete generation study'}
if(!$Original){
    $next=& $PSCommandPath -Connect $Connect -Joint $Joint -Original $g
    if($next){
        $g.flowPlan=$next.plan
        $g.flowUpdated=$next.updated
        $g.done=$g.done -and $next.done
        foreach($name in 'progress','reports','comparisons'){
            foreach($entry in $next[$name].GetEnumerator()){
                $g[$name].Add($entry.Key,$entry.Value)
            }
        }
        for($i=0;$i -lt 2;$i++){
            if($g.lanes[$i] -eq 'complete' -or $next.lanes[$i] -notin 'waiting','queued'){
                $g.lanes[$i]=$next.lanes[$i]
            }
        }
    }
}
return $g
