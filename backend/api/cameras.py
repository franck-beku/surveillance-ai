# ──────────────────────────────────────────────────────────────────────────────
# api/cameras.py
#
# Routes FastAPI pour la gestion des caméras et des zones interdites.
#
# Endpoints :
#   GET    /cameras              → liste toutes les caméras
#   POST   /cameras              → ajouter une caméra
#   GET    /cameras/{id}         → détail d'une caméra
#   PATCH  /cameras/{id}         → modifier une caméra
#   DELETE /cameras/{id}         → supprimer une caméra
#   POST   /cameras/{id}/start   → démarrer l'analyse
#   POST   /cameras/{id}/stop    → arrêter l'analyse
#   GET    /cameras/{id}/zones   → zones d'une caméra
#   POST   /cameras/{id}/zones   → créer une zone
#   PATCH  /cameras/{id}/zones/{zone_id} → modifier une zone
#   DELETE /cameras/{id}/zones/{zone_id} → supprimer une zone
# ──────────────────────────────────────────────────────────────────────────────

import asyncio
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger

from database.connection import get_db
from database.schemas import CameraCreate, CameraUpdate, CameraRead, ZoneCreate, ZoneUpdate, ZoneRead
from database import crud
from core.camera_manager import camera_manager
from detectors.zone_monitor import ZoneDefinition

router = APIRouter(prefix="/cameras", tags=["cameras"])


# ══════════════════════════════════════════════════════════════
# Caméras
# ══════════════════════════════════════════════════════════════

@router.get("/", response_model=list[CameraRead])
async def list_cameras(db: AsyncSession = Depends(get_db)):
    """Retourne toutes les caméras configurées."""
    return await crud.get_cameras(db)


@router.post("/", response_model=CameraRead, status_code=status.HTTP_201_CREATED)
async def create_camera(data: CameraCreate, db: AsyncSession = Depends(get_db)):
    """Ajoute une nouvelle caméra. Ne la démarre pas automatiquement."""
    return await crud.create_camera(db, data)


@router.get("/{camera_id}", response_model=CameraRead)
async def get_camera(camera_id: str, db: AsyncSession = Depends(get_db)):
    """Retourne le détail d'une caméra avec ses zones."""
    camera = await crud.get_camera(db, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Caméra introuvable")
    return camera


@router.patch("/{camera_id}", response_model=CameraRead)
async def update_camera(
    camera_id: str,
    data: CameraUpdate,
    db: AsyncSession = Depends(get_db),
):
    """Modifie les paramètres d'une caméra (nom, source, FPS...)."""
    camera = await crud.update_camera(db, camera_id, data)
    if not camera:
        raise HTTPException(status_code=404, detail="Caméra introuvable")
    return camera


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_camera(camera_id: str, db: AsyncSession = Depends(get_db)):
    """Supprime une caméra et toutes ses zones. L'arrête si active."""
    camera_manager.stop_camera(camera_id)
    deleted = await crud.delete_camera(db, camera_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Caméra introuvable")


# ══════════════════════════════════════════════════════════════
# Contrôle du flux vidéo
# ══════════════════════════════════════════════════════════════

@router.post("/{camera_id}/start")
async def start_camera(camera_id: str, db: AsyncSession = Depends(get_db)):
    """
    Démarre l'analyse vidéo d'une caméra dans un thread dédié.
    Passe la boucle asyncio FastAPI au VideoProcessor pour que
    les alertes puissent être sauvegardées depuis le thread vidéo.
    """
    camera = await crud.get_camera(db, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Caméra introuvable")

    if camera_id in camera_manager.active_cameras:
        raise HTTPException(status_code=400, detail="Caméra déjà active")

    # Convertir les zones DB en ZoneDefinition pour le ZoneMonitor
    zones = [
        ZoneDefinition(
            zone_id=z.id,
            name=z.name,
            polygon=[(p[0], p[1]) for p in z.polygon],
            active=z.active,
            color=z.color,
        )
        for z in camera.zones if z.active
    ]

    # Importer le WebSocket broadcaster
    try:
        from main import broadcast_alert
    except ImportError:
        broadcast_alert = None

    from database.connection import AsyncSessionLocal

    success = camera_manager.start_camera(
        camera_id=camera.id,
        camera_name=camera.name,
        source=camera.source,
        ws_broadcast=broadcast_alert,
        db_session_factory=AsyncSessionLocal,
        zones=zones,
    )

    if not success:
        raise HTTPException(status_code=500, detail="Impossible de démarrer la caméra")

    # ── Passer la boucle asyncio FastAPI au VideoProcessor ────
    # Le thread vidéo est synchrone — il ne peut pas créer de coroutines.
    # On lui passe la boucle du thread principal pour run_coroutine_threadsafe.
    try:
        loop = asyncio.get_event_loop()
        processor = camera_manager.get_processor(camera_id)
        if processor and loop.is_running():
            processor.set_main_loop(loop)
            logger.info(f"Boucle asyncio transmise au VideoProcessor : {camera.name}")
    except Exception as e:
        logger.warning(f"Impossible de transmettre la boucle asyncio : {e}")

    # Mettre à jour le statut en base
    await crud.update_camera(db, camera_id, CameraUpdate(active=True))

    logger.info(f"Caméra démarrée via API : {camera.name}")
    return {"message": f"Caméra '{camera.name}' démarrée", "camera_id": camera_id}


@router.post("/{camera_id}/stop")
async def stop_camera(camera_id: str, db: AsyncSession = Depends(get_db)):
    """Arrête proprement le thread d'analyse vidéo."""
    camera = await crud.get_camera(db, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Caméra introuvable")

    camera_manager.stop_camera(camera_id)
    await crud.update_camera(db, camera_id, CameraUpdate(active=False))

    return {"message": f"Caméra '{camera.name}' arrêtée", "camera_id": camera_id}


@router.get("/{camera_id}/status")
async def camera_status(camera_id: str):
    """Retourne le statut temps réel (FPS, frames traitées)."""
    status_data = camera_manager.get_status(camera_id)
    if not status_data:
        return {"camera_id": camera_id, "active": False, "fps": 0, "frame_count": 0}
    return status_data


# ══════════════════════════════════════════════════════════════
# Zones interdites
# ══════════════════════════════════════════════════════════════

@router.get("/{camera_id}/zones", response_model=list[ZoneRead])
async def list_zones(camera_id: str, db: AsyncSession = Depends(get_db)):
    """Retourne toutes les zones interdites d'une caméra."""
    return await crud.get_zones(db, camera_id)


@router.post("/{camera_id}/zones", response_model=ZoneRead, status_code=status.HTTP_201_CREATED)
async def create_zone(
    camera_id: str,
    data: ZoneCreate,
    db: AsyncSession = Depends(get_db),
):
    """
    Crée une zone interdite pour une caméra.
    Met à jour le ZoneMonitor si la caméra est active.
    """
    camera = await crud.get_camera(db, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Caméra introuvable")

    if len(data.polygon) < 3:
        raise HTTPException(status_code=400, detail="Un polygone nécessite au moins 3 points")

    zone = await crud.create_zone(db, camera_id, data)
    await _refresh_camera_zones(camera_id, db)
    return zone


@router.patch("/{camera_id}/zones/{zone_id}", response_model=ZoneRead)
async def update_zone(
    camera_id: str,
    zone_id: str,
    data: ZoneUpdate,
    db: AsyncSession = Depends(get_db),
):
    """Modifie une zone interdite (polygone, nom, couleur, activation)."""
    zone = await crud.update_zone(db, zone_id, data)
    if not zone:
        raise HTTPException(status_code=404, detail="Zone introuvable")

    await _refresh_camera_zones(camera_id, db)
    return zone


@router.delete("/{camera_id}/zones/{zone_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_zone(
    camera_id: str,
    zone_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Supprime une zone interdite."""
    deleted = await crud.delete_zone(db, zone_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Zone introuvable")

    await _refresh_camera_zones(camera_id, db)


# ─── Utilitaire interne ───────────────────────────────────────

async def _refresh_camera_zones(camera_id: str, db: AsyncSession) -> None:
    """
    Recharge les zones depuis la DB et les pousse au thread actif.
    Appelé après toute modification de zone.
    """
    zones_db = await crud.get_zones(db, camera_id)
    zones = [
        ZoneDefinition(
            zone_id=z.id,
            name=z.name,
            polygon=[(p[0], p[1]) for p in z.polygon],
            active=z.active,
            color=z.color,
        )
        for z in zones_db
    ]
    camera_manager.update_zones(camera_id, zones)