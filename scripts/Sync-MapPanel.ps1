# Only aggregate metrics and a verified private gallery are read into the local view.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Connect,[Parameter(Mandatory)][string]$Dir)
$ErrorActionPreference='Stop'
$raw=(& $Connect -Command "cat work/runs/maps-v1/progress.json") -join "`n"
$d=$raw|ConvertFrom-Json -AsHashtable
if($d.train -ne '1c710786b5b3ae3d28af8e5177eea81574d0da8c478d685537b1fa067ca6a02c' -or
    $d.joint.tiles.small_miss -ne 875 -or $d.settings.Count -ne 22){throw 'Invalid transfer study'}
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
}
$view=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'map_panel.html'))
return $view.Replace('__MAP_DATA__',$raw.Replace('<','\u003c')).Replace('__MAP_EXAMPLES__',$gallery.Replace('<','\u003c')).Replace('__MAP_STATUS__',$(if($d.done){'done'}else{'running'}))
