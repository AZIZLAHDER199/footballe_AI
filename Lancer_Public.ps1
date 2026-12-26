$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot
$state = Join-Path $env:LOCALAPPDATA "ONZEStudio"
New-Item -ItemType Directory -Path $state -Force | Out-Null

function Stop-PreviousProcess([string]$pidFile, [string]$commandMarker) {
    if (-not (Test-Path -LiteralPath $pidFile)) { return }
    $savedPid = (Get-Content -LiteralPath $pidFile -Raw).Trim()
    if ($savedPid -match '^\d+$') {
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $savedPid" -ErrorAction SilentlyContinue
        if ($process -and $process.CommandLine.Contains($commandMarker)) {
            Stop-Process -Id ([int]$savedPid) -ErrorAction Stop
            Wait-Process -Id ([int]$savedPid) -Timeout 10 -ErrorAction SilentlyContinue
        }
    }
    Remove-Item -LiteralPath $pidFile -Force
}

Stop-PreviousProcess (Join-Path $state "studio.pid") "app.studio --public"
Stop-PreviousProcess (Join-Path $state "cloudflared.pid") "tunnel --protocol quic --url http://127.0.0.1:8765"

$listener = Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue
if ($listener) { throw "Le port 8765 est déjà utilisé. Arrêtez son serveur avant de lancer ONZE public." }

$cloudflared = Join-Path $env:USERPROFILE "Downloads\cloudflared-windows-amd64.exe"
if (-not (Test-Path -LiteralPath $cloudflared)) {
    $command = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($command) { $cloudflared = $command.Source }
}
if (-not (Test-Path -LiteralPath $cloudflared)) { throw "cloudflared est introuvable." }

$passwordPath = Join-Path $state "public-password.txt"
if (-not (Test-Path -LiteralPath $passwordPath)) {
    $bytes = New-Object byte[] 32
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    $password = [Convert]::ToBase64String($bytes).TrimEnd("=").Replace("+", "-").Replace("/", "_")
    [IO.File]::WriteAllText($passwordPath, $password, [Text.Encoding]::ASCII)
}
$password = (Get-Content -LiteralPath $passwordPath -Raw).Trim()
if ($password -notmatch '^[A-Za-z0-9_-]{40,}$') { throw "Le fichier d'authentification est invalide: $passwordPath" }
$username = "onze"

$tunnelOut = Join-Path $state "cloudflared.out.log"
$tunnelErr = Join-Path $state "cloudflared.err.log"
$studioOut = Join-Path $state "studio.out.log"
$studioErr = Join-Path $state "studio.err.log"
foreach ($log in @($tunnelOut, $tunnelErr, $studioOut, $studioErr)) {
    if (Test-Path -LiteralPath $log) { Remove-Item -LiteralPath $log -Force }
}

$tunnel = Start-Process -FilePath $cloudflared `
    -ArgumentList @("tunnel", "--protocol", "quic", "--url", "http://127.0.0.1:8765") `
    -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $tunnelOut -RedirectStandardError $tunnelErr
[IO.File]::WriteAllText((Join-Path $state "cloudflared.pid"), [string]$tunnel.Id)

$deadline = (Get-Date).AddSeconds(60)
$publicHost = $null
do {
    if ($tunnel.HasExited) { throw "cloudflared s'est arrêté. Consultez $tunnelErr" }
    $logText = ""
    foreach ($log in @($tunnelOut, $tunnelErr)) {
        if (Test-Path -LiteralPath $log) { $logText += (Get-Content -LiteralPath $log -Raw -ErrorAction SilentlyContinue) }
    }
    $match = [regex]::Match($logText, 'https://([a-z0-9-]+\.trycloudflare\.com)')
    if ($match.Success) { $publicHost = $match.Groups[1].Value; break }
    Start-Sleep -Milliseconds 500
} while ((Get-Date) -lt $deadline)
if (-not $publicHost) { throw "Aucun domaine Cloudflare reçu. Consultez $tunnelErr" }

$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    $pythonCommand = Get-Command python -ErrorAction Stop
    $python = $pythonCommand.Source
}
$oldHost = $env:ONZE_PUBLIC_HOST
$oldUser = $env:ONZE_PUBLIC_USER
$oldPassword = $env:ONZE_PUBLIC_PASSWORD
$env:ONZE_PUBLIC_HOST = $publicHost
$env:ONZE_PUBLIC_USER = $username
$env:ONZE_PUBLIC_PASSWORD = $password
try {
    $studio = Start-Process -FilePath $python `
        -ArgumentList @("-u", "-m", "app.studio", "--public") `
        -WorkingDirectory $repo -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $studioOut -RedirectStandardError $studioErr
} finally {
    $env:ONZE_PUBLIC_HOST = $oldHost
    $env:ONZE_PUBLIC_USER = $oldUser
    $env:ONZE_PUBLIC_PASSWORD = $oldPassword
}
[IO.File]::WriteAllText((Join-Path $state "studio.pid"), [string]$studio.Id)

$auth = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes("${username}:${password}"))
$deadline = (Get-Date).AddSeconds(90)
$ready = $false
do {
    if ($studio.HasExited) { throw "ONZE Studio s'est arrêté. Consultez $studioErr" }
    $request = [Net.HttpWebRequest]::Create("http://127.0.0.1:8765/api/health")
    $request.Host = $publicHost
    $request.Headers.Add("Authorization", "Basic $auth")
    $request.Timeout = 3000
    try {
        $response = $request.GetResponse()
        $reader = New-Object IO.StreamReader($response.GetResponseStream())
        $health = $reader.ReadToEnd() | ConvertFrom-Json
        $reader.Dispose()
        $response.Dispose()
        if ($health.service -ne "Onze Football AI") { throw "Réponse santé inattendue du studio." }
        $ready = $true
    } catch [Net.WebException] {
        if ($_.Exception.Response) { throw }
        Start-Sleep -Milliseconds 500
    }
} while (-not $ready -and (Get-Date) -lt $deadline)
if (-not $ready) { throw "ONZE Studio ne répond pas. Consultez $studioErr" }

$publicUrl = "https://$publicHost/"
Write-Host "ONZE Studio: $publicUrl" -ForegroundColor Green
Write-Host "Utilisateur: $username"
Write-Host "Mot de passe: $password"
Write-Host "Identifiants enregistrés dans $passwordPath"
Write-Host "Logs: $state"
Start-Process $publicUrl
