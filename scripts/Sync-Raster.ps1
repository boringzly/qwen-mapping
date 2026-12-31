# Load only pinned, evaluated studies. Native imagery stays in the local dashboard.
param([string]$Connect,[string]$Dir)
$ErrorActionPreference='Stop'
$pilot=Get-Content (Join-Path $PSScriptRoot '../docs/RASTER_PILOT.json') -Encoding utf8 -Raw|ConvertFrom-Json -AsHashtable
$pin='f9ceffd67289457a78e35d422af19105ce73b57e1da192919cada275a00afedb'
$parent='7cc379ddb3880e82549e1a3794f6cd1d0022eac95254813233e5e35a01d1bca2'
function Read-RasterGallery($key,$remote,$digest){
    if($digest -cnotmatch '^[a-f0-9]{64}$'){throw 'Missing raster gallery digest'}
    $file=Join-Path $Dir "private-raster-$key.json"
    if(!(Test-Path -LiteralPath $file) -or (Get-FileHash -LiteralPath $file).Hash -ne $digest){
        $temp="$file.$PID.part"
        try {
            & $Connect -Download $remote -Destination $temp
            if((Get-FileHash $temp).Hash -ne $digest){throw 'Raster gallery mismatch'}
            [IO.File]::Move($temp,$file,$true)
        }finally{
            if(Test-Path -LiteralPath $temp){Remove-Item -LiteralPath $temp}
        }
    }
    $gallery=Get-Content -LiteralPath $file -Raw -Encoding utf8|ConvertFrom-Json -AsHashtable
    if($gallery.Count -ne 12 -or @($gallery|Where-Object {$_.task -ceq 'segment'}).Count -ne 6){throw 'Partial map gallery'}
    foreach($item in $gallery){
        foreach($uri in (@($item.images)+@($item.truth)+@($item.pred.Values))){
            if($uri -cnotmatch '^data:image/(png|jpeg);base64,'){throw 'Invalid local preview'}
        }
    }
    $gallery
}
foreach($s in $pilot.studies.Values){
    if($s.parent -cne $parent -or $s.train -ne 24 -or $s.val -ne 12 -or $s.steps -ne 72 -or
       $s.models.onepass.params -ne 95824 -or $s.models.categorical.params -ne 95824 -or $s.results.Count -ne 4){throw 'Unknown pilot'}
}
$cases=@(Read-RasterGallery 'pilot' 'work/runs/raster-pilot-v1/native.private.json' $pilot.gallery)
$raw=(& $Connect -Command 'p=work/runs/raster-v1/status.json; if [[ -s "$p" ]];then base64 -w0 "$p";fi') -join ''
if(!$raw){return}
$r=[Text.UTF8Encoding]::new($false,$true).GetString([Convert]::FromBase64String($raw))|ConvertFrom-Json -AsHashtable
if($r.reference -cne $parent -or $r.plan -cne $pin -or $r.progress.Count -ne 2 -or $r.lanes.Count -ne 2 -or
    @($r.reports.Keys|Where-Object {$_ -cnotin 'onepass','categorical'}).Count){throw 'Unknown map study'}
$official=@{}
$ref=$null
foreach($k in 'onepass','categorical'){
    $p=$r.progress[$k]
    if(!$p -or $p.total -ne 9792 -or $p.step -lt 0 -or $p.step -gt 9792 -or $p.gpu -ne [int]($k -eq 'categorical')){throw 'Wrong map lane'}
    $v=$r.reports[$k]
    if(!$v){continue}
    if($p.state -ne 'complete' -or $v.job -ne $k -or $v.plan -cne $pin -or $v.weights.expanded -cne $parent -or
       $v.row.weights -cne $v.weights[$k] -or $v.maps.first_change.n -ne 22248 -or $v.maps.model.last.land.n -ne 500 -or
       $v.maps.expanded.last.land.n -ne 500 -or $v.row.satellite.n -ne 1000 -or $v.row.detector.n -ne 2784 -or
       ($k -eq 'categorical' -and $v.maps.model.first.land.n -ne 500)){throw 'Unverified map scores'}
    if(!$ref){
        $ref=$v.maps.expanded.counts
        $official.expanded=@(Read-RasterGallery 'expanded' 'work/runs/raster-v1/expanded.private-maps.json' $v.maps.expanded.gallery)
    }
    if($ref -cne $v.maps.expanded.counts){throw 'Map baseline drift'}
    $official[$k]=@(Read-RasterGallery $k "work/runs/raster-v1/$k.private-maps.json" $v.maps.model.gallery)
    for($i=0;$i -lt 12;$i++){
        if($official[$k][$i].id -cne $official.expanded[$i].id -or $official[$k][$i].truth -cne $official.expanded[$i].truth){throw 'Mismatched map comparison'}
    }
}
if($r.done -and ($r.reports.Count -ne 2 -or !$r.comparisons['onepass--categorical'])){throw 'Incomplete map study'}
return @{pilot=$pilot.studies;cases=$cases;official=$official;status=$r;done=$r.done}
