# Keep the offline gallery under ignored runs/ and never add the examples to Git.
param([Parameter(Mandatory)][string]$Connect,[Parameter(Mandatory)][string]$Dir,
      [Parameter(Mandatory)][string]$Out)
$ErrorActionPreference='Stop'
$carto=& (Join-Path $PSScriptRoot 'Sync-Carto.ps1') -Connect $Connect -Dir $Dir
$data=($carto|ConvertTo-Json -Depth 25 -Compress).Replace('<','\u003c')
$prefix=@'
<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>遥感制图 · 几何判读</title>
<style>
body{margin:0;background:#edf3f2;font:16px/1.6 "Microsoft YaHei",sans-serif;color:#244c4c}
main{box-sizing:border-box;margin:1.5vw auto;padding:2vw 3vw;max-width:1450px;background:#fff;border-radius:14px}
header{display:flex;justify-content:space-between;font-size:13px;font-weight:600;color:#086358;border-bottom:1px solid #d8e4e2;padding-bottom:13px}
</style><main><header><span>遥感解译　/　几何判读</span><span>4B　·　离线快照</span></header>
'@
$view=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'carto_panel.html'))
$html=$prefix+$view+'<script>document.getElementById("mpCarto").showData('+$data+')</script></main></html>'
[IO.File]::WriteAllText($Out,$html,[Text.UTF8Encoding]::new($false))
Get-Item -LiteralPath $Out|Select-Object Name,Length,LastWriteTime
