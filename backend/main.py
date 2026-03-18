# ──────────────────────────────────────────────────────────────────────────────
# main.py
#
# Point d'entrée de l'application FastAPI.
#
# Responsabilités :
#   - Démarrage et arrêt propre (lifespan)
#   - Configuration CORS pour le frontend React
#   - Inclusion des routes API
#   - Tâche périodique de suppression RGPD
# ──────────────────────────────────────────────────────────────────────────────

import asyncio
from contextlib import asynccontextmanager
from api.test import router as test_router

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from config.settings import settings
from database.connection import init_db, close_db, AsyncSessionLocal
from database.crud import delete_old_alerts
from core.camera_manager import camera_manager
from api.alerts import router as alerts_router
from api.cameras import router as cameras_router
from api.stream import router as stream_router
from api.websocket import router as ws_router, broadcast_alert


# ─── Tâche RGPD : suppression automatique des anciennes alertes ───

async def _rgpd_cleanup_task() -> None:
    """
    Supprime les alertes plus anciennes que DATA_RETENTION_DAYS.
    Tourne en arrière-plan, s'exécute toutes les 24h.
    Conforme au RGPD (Europe) et à la Loi 25 (Québec).
    """
    while True:
        try:
            async with AsyncSessionLocal() as session:
                count = await delete_old_alerts(session, settings.DATA_RETENTION_DAYS)
                if count > 0:
                    logger.info(f"RGPD cleanup : {count} alerte(s) supprimée(s)")
                await session.commit()
        except Exception as e:
            logger.error(f"Erreur RGPD cleanup : {e}")

        # Attendre 24h avant la prochaine exécution
        await asyncio.sleep(24 * 60 * 60)


# ─── Lifespan FastAPI (remplace les événements startup/shutdown) ──

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gère le cycle de vie de l'application.
    Code avant yield → exécuté au démarrage.
    Code après yield → exécuté à l'arrêt.
    """
    # ── Démarrage ─────────────────────────────────────────────
    logger.info(f"Démarrage de {settings.APP_NAME} v{settings.APP_VERSION}")

    # Initialiser la base de données (créer les tables si nécessaire)
    await init_db()

    # Démarrer la tâche de suppression RGPD en arrière-plan
    cleanup_task = asyncio.create_task(_rgpd_cleanup_task())
    logger.info("Tâche RGPD démarrée (suppression automatique des données)")

    logger.success(f"Serveur prêt sur http://{settings.HOST}:{settings.PORT}")

    yield  # L'application tourne ici

    # ── Arrêt propre ──────────────────────────────────────────
    logger.info("Arrêt du serveur...")

    # Arrêter tous les threads de caméras
    camera_manager.stop_all()

    # Annuler la tâche RGPD
    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass

    # Fermer la connexion base de données
    await close_db()

    logger.info("Serveur arrêté proprement")


# ─── Application FastAPI ──────────────────────────────────────

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Système de détection de comportements suspects en temps réel",
    lifespan=lifespan,
    # Désactiver les redirections automatiques /route → /route/
    # Évite les 307 Temporary Redirect sur toutes les routes API

    # Désactiver la doc en production si nécessaire
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
)

# ─── Middleware CORS ──────────────────────────────────────────
# Autorise les requêtes du frontend React
# CORS_ORIGINS contient http://localhost:5173 et http://localhost:3000
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routes API ───────────────────────────────────────────────
# Alertes : GET/PATCH/DELETE /api/alerts
app.include_router(alerts_router, prefix="/api")
# Caméras + zones : GET/POST/PATCH/DELETE /api/cameras
app.include_router(cameras_router, prefix="/api")
# Streaming MJPEG : /video_feed/{id} et /media/...
app.include_router(stream_router)
# WebSocket alertes temps réel : /ws/alerts
app.include_router(ws_router)

app.include_router(test_router, prefix="/api")


# ─── Route de santé ───────────────────────────────────────────
@app.get("/health", tags=["system"])
async def health_check():
    """
    Endpoint de vérification de santé du serveur.
    Retourne le statut, la version et le nombre de caméras actives.
    Utile pour vérifier que le backend répond avant de lancer le frontend.
    """
    return {
        "status":         "ok",
        "app":            settings.APP_NAME,
        "version":        settings.APP_VERSION,
        "active_cameras": camera_manager.camera_count,
    }


# ─── Point d'entrée direct ───────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,   # Hot reload en mode debug
        log_level="info",
    )