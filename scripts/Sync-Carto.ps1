# Only hash-pinned private previews go into the local dashboard.
param([Parameter(Mandatory)][string]$Connect,[Parameter(Mandatory)][string]$Dir)
$ErrorActionPreference='Stop'
$pin='545ee9474e32f10a741b2fb0704d1c683550331d4d6ed5e689fb217dd28f5014'
$cmd=@'
p=work/runs/carto-v1
if [[ ! -s "$p/ready.json" ]];then echo absent;exit 0;fi
sha256sum "$p/ready.json" | cut -d' ' -f1
for i in 0 1;do
    k=onepass
    if [[ $i == 1 ]];then k=categorical;fi
    cat "$p/lane$i.state"
    for stage in status verified;do
        if [[ -f "$p/$k/$stage.json" ]];then base64 -w0 "$p/$k/$stage.json";echo;else echo -;fi
    done
done
'@
$live=@(& $Connect -Command $cmd)
if($live[0] -ceq 'absent'){return}
if($live.Count -ne 7 -or $live[0] -cne $pin){throw 'Unknown geometry plan'}
$src=@{
    shared=@('trial','PILOT','private-carto.json','38bce91809625df48ea51768f12b8965042e99717869e62417dd1b5f12c6a538',28,280)
    split=@('dedicated','DEDICATED','private-carto-dedicated.json','8a05cc6545f127c58d5c61bf68fffb8095b9038bcd3392d0c742c74555fa445a',28,880)
    roof=@('roof','ROOF','private-carto-roof.json','2b96e7e6aa25b50584a7439c8a9a260544a4c64fa994d1b3882fd33bd8814311',8,480)
}
$studies=@{}
foreach($key in 'shared','split','roof'){
    $folder,$doc,$cache,$digest,$count,$steps=$src[$key]
    $metrics=Get-Content (Join-Path $PSScriptRoot "../docs/CARTO_$doc.json") -Encoding utf8 -Raw|ConvertFrom-Json -AsHashtable
    $file=Join-Path $Dir $cache
    if(!(Test-Path -LiteralPath $file) -or (Get-FileHash -LiteralPath $file).Hash -ne $digest){
        $temp="$file.$PID.part"
        try{
            & $Connect -Download "work/runs/carto-pilot-v1/$folder/web.private.json" -Destination $temp
            if((Get-FileHash $temp).Hash -ne $digest){throw 'Changed geometry gallery'}
            [IO.File]::Move($temp,$file,$true)
        }finally{
            if(Test-Path -LiteralPath $temp){Remove-Item -LiteralPath $temp}
        }
    }
    $items=[IO.File]::ReadAllText($file)|ConvertFrom-Json -AsHashtable
    if($items.Count -ne $count -or $metrics.steps -ne $steps -or
       $metrics.parent -cne 'be9ffc64a175668194363692cdd923502d333f6884b395bf76c115b6685399ce'){throw 'Unknown pilot'}
    for($i=0;$i -lt $count;$i++){
        $item=$items[$i]
        if($item.kind -cnotin 'land','road','building','change' -or $item.lines.Count -ne $item.counts.shape.lines){
            throw 'Missing geometry'
        }
        if($key -ne 'shared'){
            $old=$studies.shared.examples[$(if($key -eq 'roof'){2*$i}else{$i})]
            if($item.kind -cne $old.kind -or $item.truth -cne $old.truth -or $item.pred.previous -cne $old.pred.previous){
                throw 'Inconsistent comparison'
            }
        }
    }
    $studies[$key]=@{metrics=$metrics;examples=$items}
}
$lanes=@{}
$done=$true
for($i=0;$i -lt 2;$i++){
    $k=@('onepass','categorical')[$i]
    $n=1+3*$i
    $state=$live[$n]
    if($state -cnotin 'waiting','running','complete','paused','failed','blocked'){throw 'Unknown geometry status'}
    $lane=@{state=$state}
    if($live[$n+1] -ne '-'){
        $p=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($live[$n+1]))|ConvertFrom-Json -AsHashtable
        if($p.job -cne $k -or $p.plan -cne $pin -or $p.phase -cnotin 'train','val','complete' -or
           $p.total -ne $(if($p.phase -eq 'train'){36040}else{23168}) -or $p.i -lt 0 -or $p.i -gt $p.total){throw 'Incorrect cartographic progress'}
        $lane.progress=$p
    }
    if($state -ceq 'complete'){
        $r=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($live[$n+2]))|ConvertFrom-Json -AsHashtable
        if($lane.progress.phase -cne 'complete' -or $r.job -cne $k -or $r.parent -cne $lane.progress.parent -or
           $r.plan -cne $pin -or $r.adapter -cnotmatch '^[a-f0-9]{64}$'){throw 'Unverified geometry trial'}
        foreach($a in 'previous','area','shape'){
            if($r.results.building[$a].n -ne 210 -or $r.results.road[$a].n -ne 210 -or
               $r.results.land[$a].n -ne 500 -or $r.results.change[$a].n -ne 22248){throw 'Partial geometry trial'}
        }
        $lane.result=$r
    }else{$done=$false}
    $lanes[$k]=$lane
}
return @{studies=$studies;done=$done;lanes=$lanes;time=(Get-Date -Format 'MM-dd HH:mm');prompt='生成整幅影像的地物分类图，逐像素标注耕地、林地、水域、草地、居民地、道路、大棚、园地、裸地、硬化地表和其他。'}
