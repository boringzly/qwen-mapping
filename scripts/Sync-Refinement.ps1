# Read only verified aggregate reports. Raw examples and credentials stay off the dashboard.
param([string]$Connect,[string]$Dir)
$ErrorActionPreference='Stop'
$lines=@((& $Connect -Command @'
r=work/runs/refinement-v1
test -s "$r/ready.json" || exit 0
sha256sum "$r/ready.json" | cut -d' ' -f1
TZ=Asia/Shanghai date '+%m-%d %H:%M'
g=0
for k in context_3ep refined_3ep;do
    state=waiting
    if [[ -s "$r/lane$g.state" ]];then state=$(cat "$r/lane$g.state");fi
    if [[ "$state" == running ]];then
        state=$(cat "$r/$k.state" 2>/dev/null || echo waiting)
        if flock -n "logs/refinement-$g.lock" true;then state=inactive;fi
    fi
    step=0
    if [[ -f "$r/$k.train.done" ]];then step=13584
    elif [[ -s "$r/$k.train.log" ]];then
        step=$(tail -32 "$r/$k.train.log"|awk -F"'" '/global_step\/max_steps/{for(i=1;i<NF-1;i++)if($i=="global_step/max_steps"&&$(i+2)~/^[0-9]+\/13584$/){split($(i+2),a,"/");n=a[1]}}END{print n+0}')
    fi
    echo "$state $step"
    g=$((g+1))
done
for k in context_3ep refined_3ep paired expert/rgb_aligned expert/rgb_context expert/context_3ep expert/refined_3ep;do
    if [[ -s "$r/$k.verified.json" ]];then
        file="$r/$k.audit.json"
        if [[ "$k" == expert/* ]];then file="$r/$k.json";fi
        h=$(sha256sum "$file"|cut -d' ' -f1)
        grep -Fq "\"sha\": \"$h\"" "$r/$k.verified.json" || exit 2
        echo "$h"
    else echo pending;fi
done
'@) -split '\r?\n'|Where-Object {$_})
if(!$lines.Count){return}
$ready='3bfa03839c6010fb964f15bd838f270f91e4c87758d4dbfb6119cec7026e0964'
if($lines.Count -ne 11 -or $lines[0] -cne $ready -or $lines[1] -notmatch '^\d\d-\d\d \d\d:\d\d$'){throw 'Unknown continuation'}
$view=@{sampled=$lines[1];lanes=@();reports=@{};experts=@{};paired=$false}
foreach($i in 2,3){
    if($lines[$i] -cnotmatch '^([a-z-]+) ([0-9]{1,5})$' -or [int]$Matches[2] -gt 13584){throw 'Wrong phase'}
    $view.lanes+=@{state=$Matches[1];step=[int]$Matches[2]}
}
$inputs=@{rgb_aligned='1e6fb23953f71b23ac11db1e909697f1ce38ad8f8947a0d6190d26fd72364207'
    rgb_context='a09864aff6a6530c967db6d680396e278ea274c1a1b888fa177b79a94f485d7d'}
$names='context_3ep','refined_3ep','paired','rgb_aligned','rgb_context','context_3ep','refined_3ep'
for($i=0;$i -lt $names.Count;$i++){
    $key=$names[$i]
    $sha=$lines[4+$i]
    if($sha -eq 'pending'){continue}
    if($sha -cnotmatch '^[a-f0-9]{64}$'){throw 'Invalid digest'}
    $source=if($i -lt 3){"$key.audit.json"}else{"expert/$key.json"}
    $local=Join-Path $Dir ("refinement-"+$source.Replace('/','-'))
    if(!(Test-Path -LiteralPath $local) -or (Get-FileHash -LiteralPath $local).Hash -ne $sha){
        $tmp="$local.$PID.tmp"
        try{
            & $Connect -Download "work/runs/refinement-v1/$source" -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $sha){throw 'Changed refinement report'}
            [IO.File]::Move($tmp,$local,$true)
        }finally{if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}}
    }
    $v=[IO.File]::ReadAllText($local)|ConvertFrom-Json -AsHashtable
    if($i -lt 3){
        if($v.plan -cne $ready){throw 'Different continuation plan'}
        if($i -eq 2){
            if($v.control -ne $names[0] -or $v.job -ne $names[1] -or
               $v.rows.context_3ep.weights -ne $view.reports.context_3ep.row.weights -or
               $v.rows.refined_3ep.weights -ne $view.reports.refined_3ep.row.weights){throw 'Paired runs mismatch'}
            $view.paired=$v.effects
            continue
        }
        $row=$v.rows[$key]
        if($v.control -ne 'rgb_context' -or $v.job -ne $key -or $row.detector.n -ne 2784 -or
           $row.satellite.n -ne 1000 -or $row.change.areas.small.n -ne 3964 -or
           $row.change.blank+$row.change.disjoint -ne $row.change.small_miss){throw 'Wrong task totals'}
        $inputs[$key]=$sha
        $view.reports[$key]=@{row=$row;effects=$v.effects}
    }else{
        if($v.source -ne $inputs[$key] -or $v.job -ne $key -or $v.segment.n -ne 1000 -or
           $v.detector.n -ne 2784 -or $v.vote.change.areas.small.n -ne 3964 -or
           $v.rescue.change.areas.small.n -ne 3964 -or ($v.routes|Measure-Object -Sum).Sum -ne 22248 -or
           $v.reference -ne '2ecce40ce032fb48c8d5a1f0a011736a1a10d01dd1cb22d52e95aa38617ed26c'){throw 'Different expert replay'}
        $view.experts[$key]=$v
    }
}
$view.done=([bool]$view.paired -and $view.experts.Count -eq 4 -and $view.reports.Count -eq 2)
return $view
