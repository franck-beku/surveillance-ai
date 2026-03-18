# ──────────────────────────────────────────────────────────────────────────────
# api/stream.py
#
# Endpoint MJPEG pour le streaming vidéo annoté vers le frontend React.
#
# Protocole MJPEG (Motion JPEG) :
#   - Envoie des frames JPEG en continu dans un flux multipart/x-mixed-replace
#   - Compatible avec la balise <img src="/video_feed/cam_id"> en React
#   - Latence ~100-300ms selon le réseau et la puissance du serveur
#   - Pas de dépendance externe (fonctionne avec un simple navigateur)
#
# Endpoint :
#   GET /video_feed/{camera_id} → flux MJPEG de la caméra annotée
#   GET /media/images/{filename} → capture image d'une alerte
#   GET /media/videos/{filename} → clip vidéo d'une alerte
# ──────────────────────────────────────────────────────────────────────────────

import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from loguru import logger

from core.camera_manager import camera_manager
from config.settings import settings

router = APIRouter(tags=["stream"])

# Frame de substitution quand la caméra est inactive (image noire avec texte)
# Générée une seule fois au démarrage pour éviter la régénération à chaque requête
_PLACEHOLDER_JPEG: bytes = b""


def _get_placeholder() -> bytes:
    """
    Génère une frame de substitution OpenCV quand la caméra est inactive.
    Retourne des bytes JPEG d'une image noire avec le message "Caméra inactive".
    """
    global _PLACEHOLDER_JPEG
    if _PLACEHOLDER_JPEG:
        return _PLACEHOLDER_JPEG

    try:
        import cv2
        import numpy as np

        # Image noire 640×480
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(
            img, "Camera inactive",
            (200, 240),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0,
            (100, 100, 100), 2, cv2.LINE_AA
        )
        _, jpeg = cv2.imencode(".jpg", img)
        _PLACEHOLDER_JPEG = jpeg.tobytes()
    except Exception:
        # Fallback si OpenCV non disponible
        _PLACEHOLDER_JPEG = b""

    return _PLACEHOLDER_JPEG


async def _mjpeg_generator(camera_id: str):
    """
    Générateur async qui produit les frames JPEG en continu.

    Format multipart MJPEG :
        --frame
        Content-Type: image/jpeg
        \r\n
        <données JPEG>
        \r\n

    Le navigateur/React décode ce flux et affiche les frames en temps réel.
    """
    logger.debug(f"Client MJPEG connecté : caméra {camera_id}")

    try:
        while True:
            # Récupérer la dernière frame du thread caméra
            frame_jpeg = camera_manager.get_frame(camera_id)

            if not frame_jpeg:
                # Caméra inactive → envoyer la frame de substitution
                frame_jpeg = _get_placeholder()

            if frame_jpeg:
                # Format MJPEG standard
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame_jpeg +
                    b"\r\n"
                )

            # Cadence d'envoi : ~15 fps maximum vers le frontend
            # Indépendant du FPS de traitement (qui peut être plus bas)
            await asyncio.sleep(0.067)

    except asyncio.CancelledError:
        # Client déconnecté — arrêt propre du générateur
        logger.debug(f"Client MJPEG déconnecté : caméra {camera_id}")


@router.get("/video_feed/{camera_id}")
async def video_feed(camera_id: str):
    """
    Flux vidéo MJPEG annoté pour une caméra.

    Utilisé dans React comme source d'une balise <img> :
        <img src="/video_feed/cam-uuid" />

    Le flux contient les bounding boxes, labels et alertes dessinés
    par FrameAnnotator en temps réel.
    """
    return StreamingResponse(
        _mjpeg_generator(camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            # Empêcher la mise en cache du flux vidéo
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
        }
    )


@router.get("/media/images/{filename}")
async def get_alert_image(filename: str):
    """
    Retourne la capture image d'une alerte.
    Appelé par le composant AlertCard pour afficher la miniature.
    """
    # Sécurité : empêcher le path traversal (../)
    safe_filename = Path(filename).name
    image_path    = Path(settings.ALERT_IMAGES_DIR) / safe_filename

    if not image_path.exists():
        raise HTTPException(status_code=404, detail="Image introuvable")

    return FileResponse(
        str(image_path),
        media_type="image/png",
        headers={"Cache-Control": "max-age=86400"},  # Cache 24h
    )


@router.get("/media/videos/{filename}")
async def get_alert_video(filename: str):
    """
    Retourne le clip vidéo d'une alerte (5-10 secondes).
    Appelé par le bouton de lecture dans AlertCard.
    """
    safe_filename = Path(filename).name
    video_path    = Path(settings.ALERT_VIDEOS_DIR) / safe_filename

    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Vidéo introuvable")

    return FileResponse(
        str(video_path),
        media_type="video/mp4",
        headers={"Cache-Control": "max-age=86400"},
    )