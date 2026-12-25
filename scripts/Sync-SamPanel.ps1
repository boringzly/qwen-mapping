# Return one local dashboard section. Never include private samples in the server or Git report.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Connect,[Parameter(Mandatory)][string]$Dir)
$ErrorActionPreference = 'Stop'
$state = & $Connect -Command @'
for root in work/runs/sam31-v1 work/runs/sam-v1; do
  if test -f "$root/summary.json"; then
    sha256sum "$root/summary.json" | cut -d' ' -f1
  elif test -d "$root/cases"; then
    find "$root/cases" -maxdepth 1 -name '*.counts.json' | wc -l
  else
    echo absent
  fi
done
'@
$states = ($state -join "`n").Trim() -split '\s+'
if ($states.Count -ne 2) {throw 'Incomplete SAM progress'}
foreach ($item in $states) {
    if ($item -cnotmatch '^(absent|[0-9a-f]{64})$' -and
        ($item -notmatch '^\d{1,3}$' -or [int]$item -gt 584)) {throw 'Invalid SAM progress'}
}
$latest = $states[0].Length -eq 64
$pending = ''
if (-not $latest -and $states[0] -ne 'absent') {
    $pending = '<p class="badge">SAM 3.1 已处理 {0} / 584，核验后发布对照结果</p>' -f $states[0]
}
if (-not $latest -and $states[1].Length -ne 64) {
    if ($states[1] -ne 'absent') {$pending += ' <span class="badge">SAM 2.1 已处理 {0} / 584</span>' -f $states[1]}
    if (-not $pending) {return}
    return ('<section class="box" id="sam"><h2>4B 与 SAM · 同图对照</h2>{0}<p class="small">服务器 CPU 独立验证，分割 200 条、小变化 224 对、空标注 160 对。完成核验后显示各项结果、同图掩膜和真值。</p></section>' -f $pending)
}
$name = if ($latest) {'sam31'} else {'sam'}
$state = if ($latest) {$states[0]} else {$states[1]}
$local = Join-Path $Dir "$name-panel.json"
$gallery = Join-Path $Dir "private-$name.json"
$remote = "work/runs/$name-v1"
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
    $scores.protocol.panel -ne '5ceaa14cc430d162176451f03eef235a107a23cbab4cb4e6e5353a492cfc01a0') {throw 'Unverified SAM panel'}
$modes = @('base','edge','object','recover')
if ($latest) {
    if ($scores.protocol.sam31 -ne '0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6' -or
        $scores.protocol.source -ne '8a0d491a3db545df8ef4a72893a01dbb5de8a33d') {throw 'Unexpected SAM 3.1 revision'}
    $modes += @('concept','fused','previous_edge','previous_object','previous_recover')
} elseif ($scores.protocol.sam.'model.safetensors' -ne '48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7') {throw 'Unexpected SAM 2.1 revision'}
if ($scores.rows.Count -ne $modes.Count -or $scores.effects.Count -ne ($modes.Count - 1)) {throw 'Incomplete SAM evaluation'}
Receive-VerifiedPanelFile 'private-sam.json' $gallery $scores.gallery
$examples = [IO.File]::ReadAllText($gallery)
$cases = $examples | ConvertFrom-Json -AsHashtable
if ($cases.Count -ne 13) {throw 'Incomplete panel examples'}
foreach ($mode in $modes) {
    if (-not $scores.rows[$mode] -or ($mode -ne 'base' -and -not $scores.effects["$mode − base"])) {throw 'Missing SAM score'}
    foreach ($case in $cases) {
        if (-not $case.masks[$mode]) {throw 'Missing SAM mask'}
    }
}
$view = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'sam_panel.html'))
return $view.Replace('__SAM_PENDING__',$pending).Replace('__SAM_SCORES__',$raw.Replace('<','\u003c')).Replace('__SAM_EXAMPLES__',$examples.Replace('<','\u003c'))
