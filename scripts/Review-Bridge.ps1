# Bind only the local copy to the private workstation listener. No credentials in the template.
function Set-ReviewBridge {
    param([string]$Dashboard)
    $file = Join-Path $Dashboard 'review/index.html'
    $auth = Join-Path $Dashboard 'feedback/bridge.local.json'
    if (-not (Test-Path -LiteralPath $auth)) {return}
    $cfg = [IO.File]::ReadAllText($auth) | ConvertFrom-Json
    if ($cfg.token -cnotmatch '^[0-9a-f]{64}$' -or $cfg.port -ne 17869) {throw 'Invalid local review configuration.'}
    $page = [IO.File]::ReadAllText($file)
    $endpoint = "http://127.0.0.1:$($cfg.port)"
    $bind = '<script type="application/json" id="bridge">' + (@{url=$endpoint;token=$cfg.token}|ConvertTo-Json -Compress) + '</script>'
    $pattern = '<script type="application/json" id="bridge">[^<]*</script>'
    if ($page -notmatch $pattern) {throw 'Please use the current review template.'}
    $page = $page -replace $pattern,$bind
    $page = $page.Replace('connect-src ''none'';', "connect-src $endpoint;")
    $tmp = "$file.$PID.tmp"
    [IO.File]::WriteAllText($tmp,$page,[Text.UTF8Encoding]::new($false))
    [IO.File]::Move($tmp,$file,$true)
}
