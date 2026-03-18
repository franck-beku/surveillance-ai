# ──────────────────────────────────────────────────────────────────────────────
# run.ps1 — Lance le backend FastAPI et le frontend React en parallèle
#
# Usage :
#   .\run.ps1
#
# Arrêt : fermer les deux fenêtres PowerShell ouvertes
# ──────────────────────────────────────────────────────────────────────────────

Write-Host ""
Write-Host "╔══════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║          Surveillance AI — Démarrage             ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

# ─── Vérifications préalables ─────────────────────────────────
if (-Not (Test-Path "backend\requirements.txt")) {
    Write-Host "✗ Dossier backend introuvable. Lancez d'abord : .\setup.ps1" -ForegroundColor Red
    exit 1
}

if (-Not (Test-Path "frontend\node_modules")) {
    Write-Host "✗ node_modules manquant. Lancez d'abord : .\setup.ps1" -ForegroundColor Red
    exit 1
}

# ─── Chemin absolu du projet ──────────────────────────────────
$ProjectRoot = Get-Location

# ─── Démarrer le backend dans une nouvelle fenêtre ───────────
Write-Host "▶ Démarrage du backend FastAPI..." -ForegroundColor Yellow
$BackendPath = Join-Path $ProjectRoot "backend"
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$BackendPath'; Write-Host 'Backend FastAPI' -ForegroundColor Cyan; python main.py"
) -WindowStyle Normal

Write-Host "  ✓ Fenêtre backend ouverte" -ForegroundColor Green
Write-Host "  → API  : http://localhost:8000" -ForegroundColor Gray
Write-Host "  → Docs : http://localhost:8000/docs" -ForegroundColor Gray

# Attendre que le backend démarre
Start-Sleep -Seconds 3

# ─── Démarrer le frontend dans une nouvelle fenêtre ──────────
Write-Host ""
Write-Host "▶ Démarrage du frontend React..." -ForegroundColor Yellow
$FrontendPath = Join-Path $ProjectRoot "frontend"
Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$FrontendPath'; Write-Host 'Frontend React' -ForegroundColor Cyan; npm run dev"
) -WindowStyle Normal

Write-Host "  ✓ Fenêtre frontend ouverte" -ForegroundColor Green
Write-Host "  → Dashboard : http://localhost:3000" -ForegroundColor Gray

Write-Host ""
Write-Host "╔══════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║  Deux fenêtres PowerShell ont été ouvertes        ║" -ForegroundColor Cyan
Write-Host "║  Fermez-les pour arrêter les serveurs            ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""