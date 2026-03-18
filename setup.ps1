# ──────────────────────────────────────────────────────────────────────────────
# setup.ps1 — Installation initiale du projet (Windows PowerShell)
#
# Usage :
#   .\setup.ps1
# ──────────────────────────────────────────────────────────────────────────────

Write-Host ""
Write-Host "╔══════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║        Surveillance AI — Installation            ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""

# ─── Backend Python ───────────────────────────────────────────
Write-Host "▶ Installation des dépendances Python..." -ForegroundColor Yellow
Set-Location backend

# Installer les dépendances dans le venv actif
pip install --upgrade pip -q
pip install -r requirements.txt
Write-Host "  ✓ Dépendances Python installées" -ForegroundColor Green

# Créer le fichier .env si inexistant
if (-Not (Test-Path ".env")) {
    @"
APP_NAME=Surveillance AI
DEBUG=true
HOST=0.0.0.0
PORT=8000
DATABASE_URL=sqlite+aiosqlite:///./surveillance.db
DATA_RETENTION_DAYS=30
"@ | Set-Content .env
    Write-Host "  ✓ Fichier .env créé" -ForegroundColor Green
}

# Créer les dossiers de stockage
New-Item -ItemType Directory -Force -Path "storage\alerts\images" | Out-Null
New-Item -ItemType Directory -Force -Path "storage\alerts\videos" | Out-Null
New-Item -ItemType Directory -Force -Path "models\weights"        | Out-Null
Write-Host "  ✓ Dossiers de stockage créés" -ForegroundColor Green

Set-Location ..

# ─── Frontend Node.js ─────────────────────────────────────────
Write-Host ""
Write-Host "▶ Installation des dépendances Node.js..." -ForegroundColor Yellow
Set-Location frontend
npm install
Set-Location ..
Write-Host "  ✓ Dépendances Node.js installées" -ForegroundColor Green

Write-Host ""
Write-Host "╔══════════════════════════════════════════════════╗" -ForegroundColor Cyan
Write-Host "║         Installation terminée ✓                  ║" -ForegroundColor Cyan
Write-Host "║                                                   ║" -ForegroundColor Cyan
Write-Host "║  Lancez le projet avec :  .\run.ps1              ║" -ForegroundColor Cyan
Write-Host "╚══════════════════════════════════════════════════╝" -ForegroundColor Cyan
Write-Host ""