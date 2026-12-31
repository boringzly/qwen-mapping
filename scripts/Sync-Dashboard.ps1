# PowerShell 7, run from the original workstation. Private galleries stay under runs/.
[CmdletBinding()]
param([switch]$Watch, [switch]$ThroughMasks, [switch]$ThroughExtension, [switch]$ThroughWeekend,
      [switch]$ThroughRefine, [switch]$ThroughCoverage, [switch]$ThroughZoom, [switch]$ThroughAtlas,
      [switch]$ThroughDetail, [switch]$ThroughRescue, [switch]$ThroughBalance, [switch]$ThroughCascade,
      [switch]$ThroughQuery, [switch]$ThroughScale, [switch]$ThroughMaps)
$ErrorActionPreference = 'Stop'
if ($ThroughMaps) {$ThroughScale=$true}
if ($ThroughScale) {$ThroughQuery=$true}
if ($ThroughQuery) {$ThroughCascade=$true}
if ($ThroughCascade) {$ThroughBalance=$true}
if ($ThroughBalance) {$ThroughRescue=$true}
if ($ThroughRescue) {$ThroughDetail=$true}
if ($ThroughDetail) {$ThroughAtlas=$true}
if ($ThroughAtlas) {$ThroughZoom=$true}
if ($ThroughZoom) {$ThroughCoverage=$true}
if ($ThroughCoverage) {$ThroughRefine=$true}
if ($ThroughRefine) {$ThroughWeekend=$true}
if ($ThroughWeekend) {$ThroughExtension=$true}
if ($ThroughExtension) {$ThroughMasks=$true}
$project = Split-Path -Parent $PSScriptRoot
$connect = Join-Path $project 'runs/handoff/Connect-Project.ps1'
if (-not (Test-Path -LiteralPath $connect)) {throw 'The private workstation connection helper is missing.'}
$dir = Join-Path $project 'runs/dashboard'
New-Item -ItemType Directory -Path $dir -Force | Out-Null
$target = Join-Path $dir 'index.html'
$temp = Join-Path $dir "dashboard-$PID.tmp"
$rescueFirst = $false
$end = [datetime]::UtcNow.AddHours($(if ($ThroughMaps) {240} elseif ($ThroughAtlas) {73} elseif ($ThroughZoom) {25} elseif ($ThroughCoverage) {8} elseif ($ThroughWeekend) {74} elseif ($ThroughMasks) {14} else {8}))
# Bound stalled network transfers only in the dedicated -File watcher process.
# Terminate the transfer, leaving Connect-Project's cleanup and the retry loop intact.
$cli=[Environment]::GetCommandLineArgs()
$fileIndex=[Array]::IndexOf([string[]]($cli | ForEach-Object {$_.ToLowerInvariant()}),'-file')
$guard=$null
if ($Watch -and $IsWindows -and $fileIndex -ge 0 -and
    [IO.Path]::GetFileName($cli[$fileIndex+1]) -eq 'Sync-Dashboard.ps1') {
    $guard=Start-ThreadJob -ArgumentList $PID,([datetime]::Now) -ScriptBlock {
        param($ownerPid,$start)
        while ($true) {
            Start-Sleep -Seconds 30
            $query="ParentProcessId=$ownerPid AND (Name='ssh.exe' OR Name='scp.exe')"
            foreach ($child in Get-CimInstance Win32_Process -Filter $query -ErrorAction SilentlyContinue) {
                if ($child.CreationDate -ge $start -and $child.CreationDate -lt [datetime]::Now.AddMinutes(-3)) {
                    $transfer=Get-Process -Id $child.ProcessId -ErrorAction SilentlyContinue
                    if ($transfer -and $transfer.StartTime -lt [datetime]::Now.AddMinutes(-3) -and
                        $transfer.Name -in @('ssh','scp')) {
                        Stop-Process -InputObject $transfer -ErrorAction SilentlyContinue
                    }
                }
            }
        }
    }
}
try {
do {
    try {
        $remotePage=if ($ThroughCascade) {'work/runs/cascade-v1/index.html'} elseif ($ThroughBalance) {'work/runs/balance-v1/index.html'} elseif ($ThroughRescue) {'work/runs/rescue-v1/index.html'} elseif ($ThroughDetail) {'work/runs/detail-v1/index.html'} elseif ($ThroughAtlas) {'work/runs/atlas-v1/index.html'} else {'work/runs/dashboard/index.html'}
        if ($ThroughQuery) {$remotePage='work/runs/query-v1/index.html'}
        if ($ThroughScale) {$remotePage='work/runs/scale-v1/index.html'}
        & $connect -Download $remotePage -Destination $temp
        $page = [IO.File]::ReadAllText($temp)
        if (-not $page.StartsWith('<!doctype html>') -or -not $page.TrimEnd().EndsWith('</html>') -or
            -not $page.Contains('id="data" type="application/json"')) {throw 'Incomplete dashboard.'}
        $extensionReady=$page.Contains('"extension": {"done": true')
        $coverageReady=$page -match '"coverage":\s*\{"done":\s*true'
        $zoomReady=$page -match '"zoom":\s*\{"done":\s*true'
        $atlasReady=$page -match '"atlas":\s*\{"done":\s*true'
        $cascadeReady=$page -match '"cascade":\s*\{"done":\s*true,\s*"rows":'
        $scaleReady=$page -match '"scale":\s*\{"done":\s*true,\s*"rows":'
        if ($ThroughScale -and -not $page.Contains('"scale": {"done":')) {throw 'Missing scale dashboard'}
        $queryReady=$page -match '"query":\s*\{"done":\s*true,\s*"rows":'
        if ($ThroughQuery -and -not $page.Contains('"query": {"done":')) {throw 'Missing query dashboard'}
        if ($ThroughCascade -and -not $page.Contains('"cascade": {"done":')) {throw 'Missing cascade dashboard'}
        $balanceReady=$page -match '"balance":\s*\{"done":\s*true,\s*"rows":'
        $rescueReady=$page -match '"rescue":\s*\{"done":\s*true,\s*"rows":\s*\{"rescue":'
        $detailReady=$page -match '"detail":\s*\{"done":\s*true,\s*"rows":\s*\{"fusion":'
        if ($ThroughRescue -and -not $detailReady) {
            # The live HTML was deployed before the schedule changed. Check the actual lane order.
            if (-not $rescueFirst) {
                $order = & $connect -Command 'if test -s work/runs/rescue-v1/priority.plan; then cat work/runs/rescue-v1/priority.plan; fi'
                $rescueFirst = (($order -join ' ') -replace '\s+', ' ').Trim() -ceq 'fusion77 proposal mining proposal_mining rescue77 temporal hires rescue window proposal_window window_mining spatial'
            }
            if ($rescueFirst) {
                $note='<p class="small" id="rescueOrder"><b>小变化专项优先</b>　各卡完成当前复测后，先跑本卡的 4 组小变化实验，再跑后移的组合。GPU 1 最后跑指令边界＋多尺度，GPU 0 最后跑多尺度＋双时相对齐。</p>'
                $slot='<div class="small" id="rcQueue"></div>'
                $page=$page.Replace($slot,$note+$slot).Replace("lane[dt.lanes[i]]||dt.lanes[i]","dt.lanes[i]==='waiting'?'等待本卡专项完成':lane[dt.lanes[i]]||dt.lanes[i]")
                $page=$page.Replace("deferred:'未启动'","deferred:'已后移'")
                [IO.File]::WriteAllText($temp, $page, [Text.UTF8Encoding]::new($false))
            }
        }
        $refineReady=($page -match '"refine":\s*\{"done":\s*true') -or
            ($page -match '"refine":\s*\{"done":\s*false,\s*"finished":\s*true,\s*"cutoff":\s*true')
        $weekendReady=$page -match '"weekend":\s*\{"done":\s*(true|false),\s*"finished":\s*true'
        if (Test-Path -LiteralPath (Join-Path $dir 'review/index.html')) {
            $section = @'
<section class="box" id="private-review">
<div class="flex"><h2>影像判读与掩膜对照</h2>
<a class="reviewLink" href="review/index.html" target="_blank" rel="noopener">单独打开判读页 ↗</a></div>
<p class="small">训练 120 条 · 验证 112 条。判读页顶部显示“已写入本机”后，无需导出。若浏览器拦截内嵌页面，请单独打开。</p>
<iframe title="私有影像复核" src="review/index.html" style="width:100%;height:clamp(700px,85vh,980px);border:none;border-radius:10px"></iframe>
</section>
'@
            $page = $page.Replace("default-src 'none';","default-src 'none'; frame-src 'self' file:;")
            $scope = '<p class="small">变化标注以建设用地为主，林、草、耕地、水体样本较少。空标注图中的预测是待核实的差异。判读变化时可直接在备注区选地类。</p>'
            $page = $page.Replace('<!--PRIVATE_REVIEW-->', $scope + $section)
            $page = $page.Replace('负图误报面积 ↓','空标注图预测占比 ↓').Replace('误报面积汇总 12,603 对无变化图幅，越低越好。','12,603 对空标注图的预测面积按像素汇总，标注外的变化有待复核。')
            $page = $page.Replace('<!--PRIVATE_LINK-->','<a style="color:#a0ead7" href="#private-review">影像判读</a>')
            $page = $page.Replace('本页离线可用，无外部请求。用浏览器打印可保存 PDF。仅展示指标，不含训练影像、标注、私有路径或逐样本记录。','私有离线版含影像和真值，请勿公开。训练期间刷新可获取最近的本机快照。')
            [IO.File]::WriteAllText($temp, $page, [Text.UTF8Encoding]::new($false))
        }
        $gallery = Join-Path $dir 'private-gallery.json'
        if ($ThroughMasks -and $page.Contains('"masks":') -and -not (Test-Path -LiteralPath $gallery)) {
            $source = 'work/runs/objects-v1/private-gallery.json'
            $expected = (& $connect -Command "sha256sum $source").Split(' ')[0]
            if ($expected -notmatch '^[a-f0-9]{64}$') {throw 'Missing gallery digest'}
            $transfer = Join-Path $dir "gallery-$PID.tmp"
            & $connect -Download $source -Destination $transfer
            if ((Get-FileHash -LiteralPath $transfer).Hash -ne $expected) {throw 'Gallery transfer failed'}
            [IO.File]::Move($transfer, $gallery, $true)
        }
        if ($page.Contains('"objects":') -and $page.Contains('<!--PRIVATE_GALLERY-->') -and (Test-Path -LiteralPath $gallery)) {
            $json = [IO.File]::ReadAllText($gallery)
            $parsed = $json | ConvertFrom-Json -AsHashtable
            if ($parsed.items.Count -ne 20 -or $parsed.manifest -ne '34a7930388a5379f6c6b5c68c87ff0085154185ca9a54c0918b202d5f3dfe257') {
                throw 'Unexpected private gallery.'
            }
            $template = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'object_gallery.html'))
            $landPath = Join-Path $dir 'private-land.json'
            $landJson = '{"items":[]}'
            if ($ThroughMasks -and $page.Contains('"masks":') -and $page.Contains('data-status="done"') -and
                -not (Test-Path -LiteralPath $landPath)) {
                $source = 'work/runs/objects-v1/private-land.json'
                $expected = (& $connect -Command "if test -s $source; then sha256sum $source; else echo pending; fi").Split(' ')[0]
                if ($expected -match '^[a-f0-9]{64}$') {
                    $transfer = Join-Path $dir "land-$PID.tmp"
                    & $connect -Download $source -Destination $transfer
                    if ((Get-FileHash -LiteralPath $transfer).Hash -ne $expected) {throw 'Land gallery transfer failed'}
                    [IO.File]::Move($transfer, $landPath, $true)
                }
            }
            if (Test-Path -LiteralPath $landPath) {
                $landJson=[IO.File]::ReadAllText($landPath)
                $land=$landJson | ConvertFrom-Json -AsHashtable
                if ($land.items.Count -ne 26 -or $land.manifest -ne '3e1cc8d0224786049b6986eacc320d994b76f087de7de2b1ddbc28990087e535') {
                    throw 'Unexpected land gallery.'
                }
            }
            $page=$page.Replace('<a style="color:#a0ead7" href="#private-review">影像判读</a>','<a style="color:#a0ead7" href="#ten-gallery">掩膜对照</a><a style="color:#a0ead7" href="#private-review">影像判读</a>')
            $template=$template.Replace('__LAND__', $landJson.Replace('<','\u003c'))
            $nirJson = '{"items":[]}'
            if ($page.Contains('"nir":')) {
                $nirPath = Join-Path $dir 'private-nir.json'
                if ($ThroughMasks) {
                    $source = 'work/runs/nir-v1/private-nir.json'
                    $expected = (& $connect -Command "sha256sum $source").Split(' ')[0]
                    if ($expected -notmatch '^[a-f0-9]{64}$') {throw 'Missing NIR gallery digest'}
                    if (-not (Test-Path -LiteralPath $nirPath) -or (Get-FileHash -LiteralPath $nirPath).Hash -ne $expected) {
                        $transfer = Join-Path $dir "nir-$PID.tmp"
                        & $connect -Download $source -Destination $transfer
                        if ((Get-FileHash -LiteralPath $transfer).Hash -ne $expected) {throw 'NIR gallery transfer failed'}
                        [IO.File]::Move($transfer, $nirPath, $true)
                    }
                }
                if (Test-Path -LiteralPath $nirPath) {
                    $nirJson=[IO.File]::ReadAllText($nirPath)
                    $nir=$nirJson | ConvertFrom-Json -AsHashtable
                    $scores=[regex]::Match($page,'id="data" type="application/json">(.+?)</script>').Groups[1].Value | ConvertFrom-Json -AsHashtable
                    if ($nir.items.Count -ne 20 -or $nir.models.Count -ne 7 -or
                        $nir.manifest -ne '3e1cc8d0224786049b6986eacc320d994b76f087de7de2b1ddbc28990087e535') {
                        throw 'Unexpected NIR gallery'
                    }
                    foreach ($name in $nir.models.Keys) {
                        if ($nir.models[$name].rgb -ne $scores.nir.weights[$name].rgb -or
                            $nir.models[$name].sha256 -ne $scores.nir.weights[$name].sha256) {throw 'Stale NIR gallery'}
                    }
                }
            }
            $template=$template.Replace('__NIR__', $nirJson.Replace('<','\u003c'))
            $extJson='{"items":[]}'
            if ($extensionReady) {
                $extPath=Join-Path $dir 'private-extension.json'
                if ($ThroughMasks) {
                    $source='work/runs/extension-v1/private-extension.json'
                    $expected=(& $connect -Command "sha256sum $source").Split(' ')[0]
                    if ($expected -notmatch '^[a-f0-9]{64}$') {throw 'Missing training gallery digest'}
                    if (-not (Test-Path -LiteralPath $extPath) -or (Get-FileHash -LiteralPath $extPath).Hash -ne $expected) {
                        $transfer=Join-Path $dir "extension-$PID.tmp"
                        & $connect -Download $source -Destination $transfer
                        if ((Get-FileHash -LiteralPath $transfer).Hash -ne $expected) {throw 'Training gallery transfer failed'}
                        [IO.File]::Move($transfer,$extPath,$true)
                    }
                }
                if (Test-Path -LiteralPath $extPath) {
                    $extJson=[IO.File]::ReadAllText($extPath)
                    $ext=$extJson | ConvertFrom-Json -AsHashtable
                    $summary=[regex]::Match($page,'id="data" type="application/json">(.+?)</script>').Groups[1].Value | ConvertFrom-Json -AsHashtable
                    if ($ext.items.Count -ne 66 -or $ext.models.Count -ne 4) {throw 'Incomplete training gallery'}
                    foreach ($name in @('prior','A','B','C')) {
                        if (-not $ext.models[$name] -or $ext.models[$name] -ne $summary.extension.weights[$name]) {
                            throw 'Training gallery model mismatch'
                        }
                    }
                }
            }
            $weekJson='{"predictions":{}}'
            if ($weekendReady -and $extensionReady -and (Test-Path -LiteralPath $extPath)) {
                $weekPath=Join-Path $dir 'private-weekend.json'
                if ($ThroughWeekend) {
                    $source='work/runs/weekend-v1/private-weekend.json'
                    $expected=(& $connect -Command "if test -s $source; then sha256sum $source; else echo pending; fi").Split(' ')[0]
                    if ($expected -match '^[a-f0-9]{64}$' -and (-not (Test-Path -LiteralPath $weekPath) -or
                            (Get-FileHash -LiteralPath $weekPath).Hash -ne $expected)) {
                        $transfer=Join-Path $dir "weekend-$PID.tmp"
                        & $connect -Download $source -Destination $transfer
                        if ((Get-FileHash -LiteralPath $transfer).Hash -ne $expected) {throw 'Weekend gallery transfer failed'}
                        [IO.File]::Move($transfer,$weekPath,$true)
                    }
                }
                if (Test-Path -LiteralPath $weekPath) {
                    $weekJson=[IO.File]::ReadAllText($weekPath)
                    $week=$weekJson|ConvertFrom-Json -AsHashtable
                    if ($week.base -ne (Get-FileHash -LiteralPath $extPath).Hash -or $week.predictions.Count -ne 11) {
                        throw 'Weekend gallery reference mismatch'
                    }
                    foreach ($key in $week.predictions.Keys) {
                        $model=$summary.weekend.rows[$key]
                        if ($model.state -ne 'complete' -or $week.models[$key] -ne $model.sha256 -or
                            $week.predictions[$key].Count -ne $ext.items.Count) {throw 'Weekend gallery model mismatch'}
                    }
                    foreach ($study in @('refine','coverage','zoom','atlas','detail','rescue','balance','cascade','query','scale')) {
                        $report=$summary[$study]
                        $digest=$report.gallery
                        if ($digest -notmatch '^[a-f0-9]{64}$') {continue}
                        $download=@{scale=$ThroughScale;query=$ThroughQuery;cascade=$ThroughCascade;balance=$ThroughBalance;rescue=$ThroughRescue;detail=$ThroughDetail;atlas=$ThroughAtlas;zoom=$ThroughZoom;coverage=$ThroughCoverage;refine=$ThroughRefine}[$study]
                        $parents=@{scale=$report.parents.Count;query=$report.parents.Count;cascade=$report.parents.Count;balance=$report.parents.Count;rescue=2;detail=5;atlas=2;zoom=0;coverage=1;refine=2}[$study]
                        $allowed=@{
                            scale='^(expanded|uniform|adapt|adapt_query)$'
                            query='^(transport|semantic|direct|flow|transport77|semantic77)$'
                            cascade='^(combined|verified|coarse_fine|region|combined77|region77)$'
                            balance='^(weak_neg|strong_neg|weak_local|strong_local)$'
                            rescue='^(rescue|proposal|window|mining|proposal_window|proposal_mining|window_mining|rescue77)$'
                            detail='^(fusion|prompt|hires|warp|spatial|temporal|tiles77|fusion77)$'
                            atlas='^(semantic|edges|tiles|decoder|semantic_edges|semantic_tiles|joint|joint77)$'
                            zoom='^(control77|local77|replay|fresh|land|change|both|guard|combined|guardcd|fresh77|combined77)$'
                            coverage='^(control|local)$'
                            refine='^(joint4|small4)-(refined|control|loss|sides)$'
                        }[$study]
                        $rfPath=Join-Path $dir "private-$study.json"
                        if ($download -and (-not (Test-Path -LiteralPath $rfPath) -or
                                (Get-FileHash -LiteralPath $rfPath).Hash -ne $digest)) {
                            $transfer=Join-Path $dir "$study-$PID.tmp"
                            & $connect -Download "work/runs/$study-v1/private-$study.json" -Destination $transfer
                            if ((Get-FileHash -LiteralPath $transfer).Hash -ne $digest) {throw "$study transfer failed"}
                            [IO.File]::Move($transfer,$rfPath,$true)
                        }
                        if ((Test-Path -LiteralPath $rfPath) -and (Get-FileHash -LiteralPath $rfPath).Hash -eq $digest) {
                            $rf=[IO.File]::ReadAllText($rfPath)|ConvertFrom-Json -AsHashtable
                            if ($rf.base -ne $week.base -or $rf.predictions.Count -ne ($report.detail.Count-$parents)) {
                                throw "Different $study examples"
                            }
                            foreach ($key in $rf.predictions.Keys) {
                                if ($key -cnotmatch $allowed -or -not $report.detail.Contains($key) -or
                                    -not $rf.models[$key] -or $rf.models[$key] -ne $report.rows[$key].sha256 -or
                                    $rf.predictions[$key].Count -ne $ext.items.Count) {throw "Different $study model"}
                                $id=if ($study -eq 'refine') {$key} else {"$study-$key"}
                                $week.predictions[$id]=$rf.predictions[$key]
                                $week.models[$id]=$rf.models[$key]
                            }
                            $weekJson=$week|ConvertTo-Json -Depth 12 -Compress
                        }
                    }
                }
            }
            $decoderJson='{"items":[]}'
            if ($page.Contains('"decoder":') -and $summary.coverage.done) {
                $dcPath=Join-Path $dir 'private-decoder.json'
                if ($ThroughZoom -and -not (Test-Path -LiteralPath $dcPath)) {
                    $source='work/runs/zoom-v1/private-decoder.json'
                    $expected=(& $connect -Command "if test -s $source; then sha256sum $source; else echo pending; fi").Split(' ')[0]
                    if ($expected -match '^[a-f0-9]{64}$') {
                        $transfer=Join-Path $dir "decoder-$PID.tmp"
                        & $connect -Download $source -Destination $transfer
                        if ((Get-FileHash -LiteralPath $transfer).Hash -ne $expected) {throw 'Decoder transfer failed'}
                        [IO.File]::Move($transfer,$dcPath,$true)
                    }
                }
                if (Test-Path -LiteralPath $dcPath) {
                    $raw=[IO.File]::ReadAllText($dcPath)
                    $dc=$raw | ConvertFrom-Json -AsHashtable
                    if ($dc.items.Count -ne 8 -or $dc.sha -ne $summary.coverage.rows.local.sha256 -or
                        $dc.version -ne $summary.zoom.decoder.version) {throw 'Decoder gallery mismatch'}
                    $decoderJson=$raw
                }
            }
            $template=$template.Replace('__DECODERS__', $decoderJson.Replace('<','\u003c'))
            $template=$template.Replace('__WEEKEND__', $weekJson.Replace('<','\u003c'))
            $template=$template.Replace('__EXTENSION__', $extJson.Replace('<','\u003c'))
            $page=$page.Replace('<!--PRIVATE_LINK-->','<a style="color:#a0ead7" href="#ten-gallery">掩膜对照</a>')
            $page = $page.Replace("default-src 'none';","default-src 'none'; img-src data:;")
            $page = $page.Replace('<!--PRIVATE_GALLERY-->', $template.Replace('__GALLERY__', $json.Replace('<','\u003c')))
            [IO.File]::WriteAllText($temp, $page, [Text.UTF8Encoding]::new($false))
        }
        if ($ThroughScale -and $page.Contains('<section id="scale"')) {
            try {
                $sam = & (Join-Path $PSScriptRoot 'Sync-SamPanel.ps1') -Connect $connect -Dir $dir
                if ($sam) {
                    $slot = '<section id="scale"'
                    $page = $page.Replace($slot,($sam + $slot))
                    $page = $page.Replace('<a style="color:#a0ead7" href="#compare">','<a style="color:#a0ead7" href="#sam">SAM 同图对照</a><a style="color:#a0ead7" href="#compare">')
                    if (!$page.Contains('img-src data:')) {
                        $page = $page.Replace("default-src 'none';","default-src 'none'; img-src data:;")
                    }
                    [IO.File]::WriteAllText($temp, $page, [Text.UTF8Encoding]::new($false))
                }
            } catch {Write-Warning 'SAM panel unavailable. Updating the other studies.'}
        }
        if ($ThroughMaps) {
            $maps = & (Join-Path $PSScriptRoot 'Sync-MapPanel.ps1') -Connect $connect -Dir $dir
            $slot = if($page.Contains('<section id="sam"')) {'<section id="sam"'} else {'<section id="scale"'}
            $page = $page.Replace($slot,($maps + $slot))
            $page = $page.Replace('<a style="color:#a0ead7" href="#compare">','<a style="color:#a0ead7" href="#mpHoliday">元旦队列</a><a style="color:#a0ead7" href="#mpCarto">轮廓与路网</a><a style="color:#a0ead7" href="#mpRaster">整图制图</a><a style="color:#a0ead7" href="#mpGeneration">4B 生成式解译</a><a style="color:#a0ead7" href="#mpJoint">4B 联合实验</a><a style="color:#a0ead7" href="#mpGeo">4B 第四轮</a><a style="color:#a0ead7" href="#maps">地图专家</a><a style="color:#a0ead7" href="#compare">')
            [IO.File]::WriteAllText($temp, $page, [Text.UTF8Encoding]::new($false))
            $scaleReady = $scaleReady -and $page.Contains('id="maps" data-progress="done"')
        }
        # A reader may briefly hold the current snapshot without FILE_SHARE_DELETE.
        # Keep the old page available while retrying the same atomic replacement.
        for ($attempt=0; ; $attempt++) {
            try {
                [IO.File]::Move($temp, $target, $true)
                break
            } catch {
                $failure=$_.Exception.GetBaseException()
                if (!$IsWindows -or $attempt -ge 8 -or
                    ($failure.HResult -band 0xffff) -notin 5,32,33) {throw}
                Start-Sleep -Milliseconds (100*($attempt+1))
            }
        }
        if ((-not $ThroughScale -or $scaleReady) -and (-not $ThroughQuery -or $queryReady) -and (-not $ThroughCascade -or $cascadeReady) -and (-not $ThroughBalance -or $balanceReady) -and (-not $ThroughRescue -or $rescueReady) -and (-not $ThroughDetail -or $detailReady) -and (-not $ThroughAtlas -or $atlasReady) -and (-not $ThroughZoom -or $zoomReady) -and (-not $ThroughCoverage -or $coverageReady) -and
            (-not $ThroughRefine -or $refineReady) -and (-not $ThroughWeekend -or $weekendReady) -and
            (-not $ThroughExtension -or $extensionReady) -and
            $page.Contains('data-status="done"') -and (-not $ThroughMasks -or
              ($page.Contains('"masks":') -and (Test-Path -LiteralPath (Join-Path $dir 'private-land.json'))))) {break}
    } catch {
        if (-not $Watch) {throw}
        # Avoid logging the exception text. It can contain sample data or connection details.
        $sourceFile=[IO.Path]::GetFileName($_.InvocationInfo.ScriptName)
        $sourceLine=$_.InvocationInfo.ScriptLineNumber
        $failureType=$_.Exception.GetType().Name
        Write-Warning ("{0:s} Dashboard unavailable at {1} line {2} ({3}), retaining the previous snapshot." -f
            [datetime]::Now,$sourceFile,$sourceLine,$failureType)
    } finally {
        if (Test-Path -LiteralPath $temp) {Remove-Item -LiteralPath $temp}
    }
    if ($Watch) {Start-Sleep -Seconds $(if ($ThroughZoom) {120} elseif ($ThroughRefine) {75} elseif ($ThroughWeekend) {150} else {75})}
} while ($Watch -and [datetime]::UtcNow -lt $end)
} finally {
    if ($guard) {Remove-Job -Job $guard -Force}
}
