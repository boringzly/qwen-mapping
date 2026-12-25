# Return one local dashboard section. Never include private samples in the server or Git report.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Connect,[Parameter(Mandatory)][string]$Dir)
$ErrorActionPreference = 'Stop'
$local = Join-Path $Dir 'sam-panel.json'
$gallery = Join-Path $Dir 'private-sam.json'
$remote = 'work/runs/sam-v1'
$state = & $Connect -Command @'
if test -f work/runs/sam-v1/summary.json; then
  sha256sum work/runs/sam-v1/summary.json | cut -d' ' -f1
elif test -d work/runs/sam-v1/cases; then
  find work/runs/sam-v1/cases -maxdepth 1 -name '*.counts.json' | wc -l
else
  echo absent
fi
'@
$state = ($state -join '').Trim()
if ($state -eq 'absent') {return}
if ($state -match '^\d{1,3}$' -and [int]$state -le 584) {
    return ('<section class="box" id="sam"><div class="flex"><h2>4B 与 SAM 2.1 · 同图对照</h2><span class="badge">已处理 {0} / 584</span></div><p class="small">服务器 CPU 独立验证，分割 200 条、小变化 224 对、空标注 160 对。完成核验后显示各项结果、同图掩膜和真值。</p></section>' -f $state)
}
function Receive-VerifiedPanelFile([string]$Name,[string]$Dest,[string]$Hash) {
    if ($Hash -cnotmatch '^[0-9a-f]{64}$') {throw 'Bad SAM panel digest'}
    if ((Test-Path -LiteralPath $Dest) -and (Get-FileHash -LiteralPath $Dest).Hash -eq $Hash) {return}
    $part="$Dest.$PID.tmp"
    try {
        & $Connect -Download "$remote/$Name" -Destination $part
        if ((Get-FileHash -LiteralPath $part).Hash -ne $Hash) {throw 'SAM panel digest mismatch'}
        [IO.File]::Move($part,$Dest,$true)
    } finally {
        if (Test-Path -LiteralPath $part) {Remove-Item -LiteralPath $part}
    }
}
Receive-VerifiedPanelFile 'summary.json' $local $state
$raw = [IO.File]::ReadAllText($local)
$scores = $raw | ConvertFrom-Json -AsHashtable
if ($scores.protocol.parent -ne '03fd3a3648db0da880f6b0b1646d3e6ba4cc8537c7f3a7d39bc95abc806985e7' -or
    $scores.protocol.panel -ne '5ceaa14cc430d162176451f03eef235a107a23cbab4cb4e6e5353a492cfc01a0' -or
    $scores.protocol.sam.'model.safetensors' -ne '48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7' -or
    $scores.rows.Count -ne 4 -or $scores.effects.Count -ne 3) {throw 'Unverified SAM evaluation'}
Receive-VerifiedPanelFile 'private-sam.json' $gallery $scores.gallery
$examples = [IO.File]::ReadAllText($gallery)
if (($examples | ConvertFrom-Json -AsHashtable).Count -ne 13) {throw 'Incomplete panel examples'}
$view = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'sam_panel.html'))
return $view.Replace('__SAM_SCORES__',$raw.Replace('<','\u003c')).Replace('__SAM_EXAMPLES__',$examples.Replace('<','\u003c'))
