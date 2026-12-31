# Read-only server summary. Do not pull the per-scene reports into the queue view.
param([Parameter(Mandatory)][string]$Connect)
$ErrorActionPreference='Stop'
$cmd=@'
p=work/runs/holiday-v1
if [[ -s "$p/status.json" ]];then
    base64 -w0 "$p/status.json"; echo
    if [[ -s work/runs/gpu-observation-v1/status.json ]];then base64 -w0 work/runs/gpu-observation-v1/status.json;echo;fi
fi
'@
$raw=@(& $Connect -Command $cmd)
if(!$raw.Count){return}
function Read-QueueSnapshot([string]$value){
    [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($value))|ConvertFrom-Json -AsHashtable
}
$g=Read-QueueSnapshot $raw[0]
$studies='major','tiny','border','quiet','roads','balanced','change_edge','joint'
$pin='65e2ac8ab124d78ac651d25d4ce8ac8c9d43dacf5b1b3dedb2cada0c1fe99f33'
if($g.plan -cne $pin -or $g.reference -cne '7cc379ddb3880e82549e1a3794f6cd1d0022eac95254813233e5e35a01d1bca2' -or
   $g.lanes.Count -ne 2 -or $g.progress.Count -ne 16){throw 'Unexpected holiday plan'}
$verified=@{}
foreach($study in $studies){
    foreach($mode in 'onepass','categorical'){
        $k=$study+'_'+$mode
        $p=$g.progress[$k]
        if(!$p -or $p.step -lt 0 -or $p.step -gt 9792 -or $p.total -ne 9792 -or $p.gpu -ne [int]($mode -eq 'categorical')){
            throw 'Changed holiday lane'
        }
        $v=$g.reports[$k]
        if(!$v){continue}
        $m=$v.maps.model.last
        $b=$v.row
        if($v.job -cne $k -or $v.plan -cne $pin -or $v.control -cne 'expanded' -or $v.weights.expanded -cne $g.reference -or
           $b.weights -cne $v.weights[$k] -or $p.state -cne 'complete' -or $p.step -ne 9792 -or
           $m.land.n -ne 500 -or $b.satellite.n -ne 1000 -or $b.detector.n -ne 2784 -or
           $b.change.areas.small.n -ne 3964 -or $v.maps.first_change.n -ne 22248){
            throw 'Incomplete holiday trial'
        }
        $verified[$k]=@{seven=$b.satellite.seven;road=$m.segment.center[0];edge=$m.change.all[0];
            cd=$b.change.cd;small=$b.change.small;miss=$b.change.small_miss;fp=$b.change.any_empty;
            blankPixels=$b.change.empty_fp;detection=$b.detector.f1}
    }
}
if($verified.Count -ne $g.reports.Count -or ($g.done -and ($verified.Count -ne 16 -or $g.comparisons.Count -ne 24))){
    throw 'Inconsistent holiday totals'
}
$h=@{progress=$g.progress;reports=$verified;lanes=$g.lanes;done=$g.done;updated=$g.updated;
     pairs=$g.comparisons.Count;studies=$studies}
if($raw.Count -gt 1){
    $t=Read-QueueSnapshot $raw[1]
    if($t.cards.Count -eq 2 -and $t.cards[0].gpu -eq 0 -and $t.cards[1].gpu -eq 1){$h.telemetry=$t}
}
return $h
