# The server verifies its phase seals and weight identities before publishing this snapshot.
param([string]$Connect,$Geo)
$ErrorActionPreference='Stop'
$payload=(& $Connect -Command 'p=work/runs/joint-v1/status.json; if [[ -s "$p" ]];then base64 -w0 "$p";fi') -join ''
if(!$payload){return}
$j=[Text.UTF8Encoding]::new($false,$true).GetString([Convert]::FromBase64String($payload))|ConvertFrom-Json -AsHashtable
$pin='b85bac433dc97811adb50570dafb0995317c26d9d137eb39ac3bf3ad0f75202c'
$arms='sat','both','expanded','replay','words','video','semantic','ssl','freq','satfreq'
if($j.plan -cne $pin -or $j.progress.Count -ne $arms.Count -or $j.lanes.Count -ne 2){throw 'Different joint study'}
foreach($k in $arms){
    $p=$j.progress[$k]
    $n=if($k -in 'expanded','replay','satfreq'){9792}else{6792}
    if(!$p -or $p.gpu -notin 0,1 -or $p.total -ne $n -or $p.step -lt 0 -or $p.step -gt $n){throw 'Invalid job status'}
    $r=$j.reports[$k]
    if(!$r){continue}
    $x=$r.row
    if($r.job -ne $k -or $r.plan -cne $pin -or $x.weights -cne $j.reference[$k] -or
       $x.change.areas.small.n -ne 3964 -or $x.change.areas.large.n -ne 5681 -or $x.detector.n -ne 2784 -or
       $x.satellite.n -ne 1000 -or $x.satellite_alt.n -ne 1000 -or $p.state -ne 'complete'){throw 'Invalid metrics'}
    foreach($ctrl in 'map_4ep','geo_4ep'){
        $prev=$Geo.reports[$ctrl].row
        $delta=$r.comparisons[$ctrl].effects.change
        if(!$prev -or $r.weights[$ctrl] -cne $prev.weights -or
            $prev.change.small_miss+$delta.transition.loss[0]-$delta.transition.gain[0] -ne $x.change.small_miss -or
            $prev.change.any_empty+$delta.empty.added-$delta.empty.removed -ne $x.change.any_empty){
            throw 'Mismatched reference or change accounting'
        }
    }
}
if($j.done -and ($j.reports.Count -ne 10 -or $j.comparisons.Count -ne 10)){throw 'Incomplete final comparison'}
return $j
