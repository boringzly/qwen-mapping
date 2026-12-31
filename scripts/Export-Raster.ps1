# Export the twelve local pilot cases for offline review. No network dependencies or live results.
param([string]$Out)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$dir=Join-Path $root 'runs/dashboard'
if(!$Out){$Out=Join-Path $root 'runs/handoff/raster-maps/整图制图小试.html'}
$pilot=Get-Content (Join-Path $root 'docs/RASTER_PILOT.json') -Encoding utf8 -Raw|ConvertFrom-Json -AsHashtable
$path=Join-Path $dir 'private-raster-pilot.json'
if((Get-FileHash $path).Hash -ne $pilot.gallery){throw 'Open the local map dashboard to sync the checked private gallery first'}
$cases=Get-Content $path -Raw -Encoding utf8|ConvertFrom-Json -AsHashtable
if($cases.Count -ne 12){throw 'Incomplete pilot'}
$panel=[IO.File]::ReadAllText((Join-Path $PSScriptRoot 'map_panel.html')).Replace("`r`n","`n")
function Get-RasterPart([string]$Left,[string]$Right){
    $a=$panel.IndexOf($Left)
    $b=$panel.IndexOf($Right,$a+1)
    if($a -lt 0 -or $b -le $a){throw 'Dashboard template changed'}
    return $panel.Substring($a,$b-$a)
}
$view=Get-RasterPart '<section id="mpRaster"' '<h4>正式整图验证'
$script=Get-RasterPart 'if(d.raster && d.jointStudy?.reports?.expanded)' 'if(d.generation && d.jointStudy?.reports?.expanded)'
$script=$script.Replace('if(d.raster && d.jointStudy?.reports?.expanded){','{').Replace('s=root.status,base=d.jointStudy.reports.expanded.row','s={},base={}').Replace('known=jobs.filter(k=>s.reports[k])','known=[]')
$script=$script.Replace((Get-RasterPart ' const rows=[];
 function add(k,m,c)' ' const labels={empty:''空白对照'''),'')
$script=$script.Replace("q('').hidden=false;q('Time').textContent='北京时间 '+s.updated;","q('').hidden=false;")
$script=$script -replace "(?m)^ q\('State'\)\.textContent=.*$",""
$grid=Get-RasterPart 'function grid(where,head,rows)' 'function step(name,n,total,caption)'
$data=(@{raster=@{pilot=$pilot.studies;cases=$cases}}|ConvertTo-Json -Compress -Depth 24).Replace('<','\u003c')
$html=@"
<!doctype html><html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>4B 遥感制图 · 留出样例判读</title>
<style>
*{box-sizing:border-box}body{margin:0;padding:3vw;background:#f0f5f5;color:#203b43;font:15px/1.55 "Microsoft Yahei",system-ui,sans-serif}
main{max-width:1450px;margin:auto;padding:2.5vw;background:white;border-radius:18px}
.flex,.mp-key{display:flex;align-items:center;gap:14px;flex-wrap:wrap}.mp-key span{display:inline-flex;align-items:center;gap:5px}
.mp-key i{width:13px;height:13px;border:1px solid #647d7f;border-radius:3px}
select{padding:7px;border-radius:5px;border:1px solid #bed0d0;background:white;color:#183e46}
h4{font-size:18px;margin-bottom:6px}.small{font-size:14px;color:#526a72}.scroll{overflow:auto}
table{width:100%;font-size:14px;border-collapse:collapse}td,th{white-space:nowrap;padding:10px 12px;text-align:right;border-bottom:1px solid #dde6e6}
td:first-child,th:first-child{text-align:left}th{background:#18595a;color:white}summary{cursor:pointer;padding:16px 0}tr:last-child{background:#edf7f5}
</style><main><div class="small">Qwen3-VL-4B　/　2026 年 12 月 31 日　/　内部判读 · 含原始样例</div>
$view
</section></main><script>
const d=$data, `$=s=>document.getElementById('mp'+s), pct=x=>(x*100).toFixed(2)+'%',num=x=>x.toLocaleString('zh-CN');
$grid
$script
</script></html>
"@
[IO.Directory]::CreateDirectory((Split-Path $Out -Parent))|Out-Null
[IO.File]::WriteAllText($Out,$html,[Text.UTF8Encoding]::new($false))
