# Join only matching blind examples, once per verified model. Keep all imagery local.
param([string]$Connect,[string]$Dir,$Baseline,$Geo,$Joint,$Generation)
$ErrorActionPreference='Stop'

function Read-GeoFile([string]$Name,[string]$Remote,[string]$File,[string]$Hash){
    if($Hash -cnotmatch '^[a-f0-9]{64}$'){throw 'Invalid example checksum'}
    $path=Join-Path $Dir "private-geo-$Name-$File"
    if(!(Test-Path -LiteralPath $path) -or (Get-FileHash -LiteralPath $path).Hash -ne $Hash){
        $tmp="$path.$PID.tmp"
        try {
            & $Connect -Download "$Remote/$File" -Destination $tmp
            if((Get-FileHash -LiteralPath $tmp).Hash -ne $Hash){throw 'Changed example file'}
            [IO.File]::Move($tmp,$path,$true)
        } finally {
            if(Test-Path -LiteralPath $tmp){Remove-Item -LiteralPath $tmp}
        }
    }
    [IO.File]::ReadAllText($path)|ConvertFrom-Json -AsHashtable
}

$cases=[ordered]@{}
if($Baseline.weights -cne '3be07e703cab7292de7d613627b90b1df52a745f058148662cd2b4f95f9cb1cb'){throw 'Unknown baseline'}
$known=@('map_3ep','map_4ep','geo_4ep','sat','both','expanded','replay','words','video','semantic','ssl','freq','satfreq')
if($Generation){$known+=@($Generation.reports.Keys)}
foreach($name in $known){
    if($name -eq 'map_3ep'){
        $root='ablation-v1'
        $row=$Baseline
    }elseif($name -in 'map_4ep','geo_4ep'){
        if(!$Geo.reports[$name]){continue}
        $root='geo-v1'
        $row=$Geo.reports[$name].row
    }elseif($Generation -and $Generation.reports[$name]){
        $root=if($name -in 'flow','feedback'){'flow-v1'}else{'generation-v1'}
        $row=$Generation.reports[$name].row
    }else{
        if(!$Joint -or !$Joint.reports[$name]){continue}
        $root='joint-v1'
        $row=$Joint.reports[$name].row
    }
    $remote="work/runs/$root/scores/$name"
    $sat=Read-GeoFile $name $remote 'satellite.json' $row.results.satellite
    if($sat.weight -cne $row.weights){throw 'Wrong example model'}
    $checked=(& $Connect -Command "cat '$remote/change.checked.json'") -join ''
    $change=($checked|ConvertFrom-Json -AsHashtable).result
    foreach($task in 'satellite','change'){
        $sha=if($task -eq 'change'){$change}else{$sat.example_digest}
        $file=Read-GeoFile $name $remote "private-$task.json" $sha
        $n=if($task -eq 'change'){12}else{20}
        if($file.weight -cne $row.weights -or $file.items.Count -ne $n){throw 'Incomplete examples'}
        if($task -eq 'change' -and $file.manifest -cne '1f3f64b8d8269c786d6bc650acb1314b254dc8b26ff40ddd1b28e7fe659ade83'){throw 'Different change split'}
        foreach($item in $file.items){
            $key=$item.name
            if($name -eq 'map_3ep'){
                $cases[$key]=@{name=$key;prompt=$item.prompt;image=$item.image;earlier=$item.earlier;truth=$item.truth;models=@{}}
            }
            $case=$cases[$key]
            if(!$case -or $case.models.ContainsKey($name) -or $case.prompt -cne $item.prompt -or
                $case.image -cne $item.image -or $case.earlier -cne $item.earlier -or $case.truth -cne $item.truth){
                throw 'Unpaired validation examples'
            }
            $case.models[$name]=$item.prediction
        }
    }
}
if($cases.Count -ne 32){throw 'Missing validation cases'}
$cases.Values
