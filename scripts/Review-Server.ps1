# PowerShell 7. One project, one loopback listener and an explicit file allowlist.
[CmdletBinding()]
param([string]$Dashboard=(Join-Path (Split-Path -Parent $PSScriptRoot) 'runs/dashboard'))
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Review-Bridge.ps1')
$dir = Join-Path $Dashboard 'feedback'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$private = Join-Path $dir 'bridge.local.json'
$file = Join-Path $dir 'reviews.json'
$origin = 'http://127.0.0.1:17869'
$listener = [Net.HttpListener]::new()
$listener.Prefixes.Add("$origin/")
function Write-AtomicReview([string]$path,[string]$value) {
    $tmp = "$path.$PID.tmp"
    [IO.File]::WriteAllText($tmp,$value,[Text.UTF8Encoding]::new($false))
    [IO.File]::Move($tmp,$path,$true)
}
function Read-ReviewInventory {
    $html = [IO.File]::ReadAllText((Join-Path $Dashboard 'review/index.html'))
    $match = [regex]::Match($html,'<script id="case-data" type="application/json">([^<]+)</script>')
    if (-not $match.Success) {throw 'Missing local sample batch'}
    $batch = $match.Groups[1].Value | ConvertFrom-Json -AsHashtable -Depth 15
    $index = @{}
    foreach ($item in $batch.cases) {$index[$item.key] = $item.split}
    if ($index.Count -ne 232 -or $batch.inventory -cnotmatch '^[a-f0-9]{64}$') {throw 'Unexpected local sample batch'}
    return @{inventory=$batch.inventory;index=$index}
}
function Save-ReviewRecords($body) {
    $payload = $body | ConvertFrom-Json -AsHashtable -Depth 12
    if ($payload.inventory -cne $batch.inventory -or $payload.version -ne 1 -or
        $payload.records -isnot [System.Collections.IDictionary]) {throw 'Batch mismatch'}
    $saved = @{version=1;inventory=$batch.inventory;records=@{}}
    if (Test-Path -LiteralPath $file) {
        $saved = [IO.File]::ReadAllText($file) | ConvertFrom-Json -AsHashtable -Depth 12
        if ($saved.inventory -cne $batch.inventory) {throw 'Previous batch differs'}
    }
    $edits = @{}
    foreach ($k in $payload.records.Keys) {
        $entry = $payload.records[$k]
        if ($k -cnotmatch '^[0-9a-f]{20}$' -or -not $batch.index.ContainsKey($k) -or
            $entry -isnot [System.Collections.IDictionary] -or $entry.note.Length -gt 1000 -or
            $entry.tags.Count -gt 10 -or $entry.prefs.Count -gt 12) {throw 'Malformed review'}
        $ts = [long]$entry.modified
        if ($ts -lt 0 -or $ts -gt [datetimeoffset]::UtcNow.ToUnixTimeMilliseconds()+60000) {throw 'Invalid timestamp'}
        $previous = $saved.records[$k]
        if ($null -eq $previous -or $ts -gt [long]$previous.modified) {
            $saved.records[$k] = $entry
            $edits[$k] = $entry
        }
    }
    $json = $saved | ConvertTo-Json -Depth 12 -Compress
    if ($edits.Count -gt 0) {
        $revision = @{time=[datetimeoffset]::UtcNow.ToUnixTimeMilliseconds();records=$edits;inventory=$batch.inventory}
        [IO.File]::AppendAllText((Join-Path $dir 'history.jsonl'),($revision | ConvertTo-Json -Depth 12 -Compress)+"`n")
        Write-AtomicReview $file $json
    }
    return $json
}
function Serve-ReviewRequest($context) {
    $req = $context.Request
    $res = $context.Response
    $res.Headers['Cache-Control'] = 'no-store'
    $res.Headers['X-Content-Type-Options'] = 'nosniff'
    $res.Headers['X-Frame-Options'] = 'SAMEORIGIN'
    $res.Headers['Referrer-Policy'] = 'no-referrer'
    $path = $req.Url.AbsolutePath
    if ($req.UserHostName -cne '127.0.0.1:17869' -or -not [Net.IPAddress]::IsLoopback($req.RemoteEndPoint.Address)) {
        $res.StatusCode=403;return
    }
    if ($path -ceq '/review/save') {
        $sender = $req.Headers['Origin']
        if ($sender -cnotin @($origin,'null')) {$res.StatusCode=403;return}
        $res.Headers['Access-Control-Allow-Origin'] = $sender
        $res.Headers['Vary'] = 'Origin'
        if ($req.HttpMethod -ceq 'OPTIONS') {
            $res.Headers['Access-Control-Allow-Methods']='POST'
            $res.Headers['Access-Control-Allow-Headers']='content-type,x-qwen-review'
            $res.StatusCode=204;return
        }
        if ($req.HttpMethod -cne 'POST' -or $req.Headers['X-Qwen-Review'] -cne $cfg.token) {
            $res.StatusCode=403;return
        }
        if ($req.ContentLength64 -lt 2 -or $req.ContentLength64 -gt 3000000) {$res.StatusCode=413;return}
        $reader = [IO.StreamReader]::new($req.InputStream,[Text.Encoding]::UTF8)
        try {$body=$reader.ReadToEnd()}finally{$reader.Dispose()}
        $json = Save-ReviewRecords $body
        $bytes = [Text.Encoding]::UTF8.GetBytes($json)
        $res.ContentType='application/json; charset=utf-8'
    } elseif ($req.HttpMethod -ceq 'GET') {
        $res.Headers['Cross-Origin-Resource-Policy']='same-origin'
        if ($path -ceq '/health') {
            $bytes=[Text.Encoding]::UTF8.GetBytes("QwenReview-"+$batch.inventory)
            $res.ContentType='text/plain'
        } else {
            if ($path -ceq '/') {$path='/index.html'}
            if ($path -cnotmatch '^/(?:index[.]html|review/index[.]html|review/rgb/[a-f0-9]{64}[.]png)$') {
                $res.StatusCode=404;return
            }
            $asset = Join-Path $Dashboard $path.Substring(1)
            $bytes=[IO.File]::ReadAllBytes($asset)
            $res.ContentType=if ($path.EndsWith('.png')) {'image/png'}else{'text/html; charset=utf-8'}
        }
    } else {$res.StatusCode=405;return}
    $res.ContentLength64=$bytes.Length
    $res.OutputStream.Write($bytes,0,$bytes.Length)
}
if ($MyInvocation.InvocationName -eq '.') {return}
try {
    $listener.Start()
    $batch = Read-ReviewInventory
    if (-not (Test-Path -LiteralPath $private)) {
        $secret=[Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32)).ToLowerInvariant()
        Write-AtomicReview $private (@{port=17869;token=$secret}|ConvertTo-Json -Compress)
    }
    $cfg = [IO.File]::ReadAllText($private) | ConvertFrom-Json
    Set-ReviewBridge -Dashboard $Dashboard
    while ($listener.IsListening) {
        $context = $listener.GetContext()
        try {Serve-ReviewRequest $context}
        catch {
            try {$context.Response.StatusCode=400}catch{}
            Write-Warning ('Failed review request at line '+$_.InvocationInfo.ScriptLineNumber)
        } finally {try {$context.Response.Close()}catch{}}
    }
} finally {$listener.Close()}
