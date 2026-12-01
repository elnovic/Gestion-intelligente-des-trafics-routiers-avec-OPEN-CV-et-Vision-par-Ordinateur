# Lance la plateforme : site web (waitress) + lien public https (Cloudflare Tunnel, gratuit).
# Usage, depuis le dossier du projet :
#   powershell -ExecutionPolicy Bypass -File .\lancer.ps1            (site + lien public)
#   powershell -ExecutionPolicy Bypass -File .\lancer.ps1 -Local     (site sur ce PC seulement)
param([switch]$Local, [int]$Port = 5000)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Host "Environnement .venv introuvable : voir docs\guide_pc_windows.md, étape 1." -ForegroundColor Red; exit 1 }
& $py -c "import waitress" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "Installation de waitress..."; & $py -m pip install -q "waitress>=3.0" }

$webArgs = @("-m", "vision", "web", "--port", "$Port")
if (-not $Local) { $webArgs += "--public" }
Write-Host "Démarrage du site (une fenêtre séparée s'ouvre : la laisser ouverte)..." -ForegroundColor Cyan
$web = Start-Process -FilePath $py -ArgumentList $webArgs -WorkingDirectory $PSScriptRoot -PassThru

$ok = $false
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Milliseconds 500
    try { Invoke-WebRequest "http://127.0.0.1:$Port/login" -UseBasicParsing -TimeoutSec 2 | Out-Null; $ok = $true; break } catch {}
    if ($web.HasExited) { break }
}
if (-not $ok) { Write-Host "Le site n'a pas démarré : lire les messages dans sa fenêtre." -ForegroundColor Red; exit 1 }
Write-Host "Site prêt : http://localhost:$Port" -ForegroundColor Green

if ($Local) { Write-Host "Mode local : fermer la fenêtre du site pour l'arrêter."; exit 0 }

$cf = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not $cf) {
    $cand = @("$env:ProgramFiles\cloudflared\cloudflared.exe", "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe") | Where-Object { Test-Path $_ }
    if ($cand) { $cf = $cand[0] } else {
        Write-Host "cloudflared absent. L'installer une fois avec :  winget install --id Cloudflare.cloudflared" -ForegroundColor Yellow
        Write-Host "puis fermer et rouvrir PowerShell et relancer ce script. Le site reste accessible en local."
        exit 1
    }
} else { $cf = $cf.Source }

Write-Host ""
Write-Host "Ouverture du lien public. Chercher plus bas la ligne https://....trycloudflare.com" -ForegroundColor Cyan
Write-Host "Ce lien change à chaque lancement. Ctrl+C ici coupe le lien public (le site continue en local)."
Write-Host ""
try { & $cf tunnel --no-autoupdate --url "http://127.0.0.1:$Port" }
finally { Write-Host "Lien public fermé. Pour arrêter le site, fermer sa fenêtre." }
