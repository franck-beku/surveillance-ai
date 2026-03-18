# ──────────────────────────────────────────────────────────────────────────────
# core/alert_manager.py
#
# Gestionnaire des alertes : capture image, clip vidéo, stockage en base.
# Reçoit les événements détectés par les détecteurs et les persiste.
#
# Responsabilités :
#   1. Capturer l'image de la frame au moment de l'événement
#   2. Enregistrer un clip vidéo de 5-10 secondes autour de l'événement
#   3. Sauvegarder l'alerte en base de données
#   4. Diffuser l'alerte aux clients WebSocket connectés
#   5. Appliquer la politique de rétention RGPD / Loi 25
# ──────────────────────────────────────────────────────────────────────────────

import asyncio
import os
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from loguru import logger

from config.settings import settings
from database.models import EventTypeEnum, SeverityEnum
from database.schemas import AlertCreate


# ─── Mapping sévérité par type d'événement ────────────────────
# Défini en dur pour garantir la cohérence des alertes
EVENT_SEVERITY: dict[str, SeverityEnum] = {
    "fall":        SeverityEnum.CRITICAL,   # UC2 — risque vital immédiat
    "fight":       SeverityEnum.CRITICAL,   # UC7 — violence physique
    "panic":       SeverityEnum.CRITICAL,   # UC9 — risque de bousculade
    "intrusion":   SeverityEnum.HIGH,       # UC8 — sécurité des locaux
    "child_alone": SeverityEnum.HIGH,       # UC6 — enfant vulnérable
    "following":   SeverityEnum.HIGH,       # UC10 — harcèlement
    "crowd":       SeverityEnum.MEDIUM,     # UC4 — surveillance renforcée
    "abandoned":   SeverityEnum.MEDIUM,     # UC5 — sécurité publique
    "loitering":   SeverityEnum.LOW,        # UC3 — comportement suspect
}


class AlertManager:
    """
    Centralise la création et la diffusion des alertes.

    Utilisé par VideoProcessor à chaque événement détecté.
    Fonctionne en mode async pour ne pas bloquer le thread vidéo.

    Usage :
        manager = AlertManager(camera_id, camera_name, ws_broadcast_fn)
        await manager.create_alert("fall", frame, person_ids, confidence)
    """

    # Nombre de frames à conserver avant l'événement pour le clip vidéo
    PRE_EVENT_FRAMES  = 50   # ~5s à 10fps
    # Nombre de frames à capturer après l'événement
    POST_EVENT_FRAMES = 50   # ~5s à 10fps

    def __init__(
        self,
        camera_id: str,
        camera_name: str,
        ws_broadcast: Optional[Callable] = None,
    ):
        """
        Args:
            camera_id    : ID de la caméra source
            camera_name  : Nom affiché de la caméra
            ws_broadcast : Fonction async pour diffuser via WebSocket
                           Signature : async def broadcast(alert_dict: dict)
        """
        self._camera_id   = camera_id
        self._camera_name = camera_name
        self._ws_broadcast = ws_broadcast

        # Buffer circulaire des frames récentes pour les clips vidéo
        self._frame_buffer: deque[np.ndarray] = deque(maxlen=self.PRE_EVENT_FRAMES)
        # Files d'attente pour les clips en cours d'enregistrement
        self._pending_clips: list[dict] = []

        # Dossiers de stockage
        self._images_dir = Path(settings.ALERT_IMAGES_DIR)
        self._videos_dir = Path(settings.ALERT_VIDEOS_DIR)

        logger.debug(f"AlertManager initialisé pour caméra {camera_name}")

    def push_frame(self, frame: np.ndarray) -> None:
        """
        Ajoute une frame au buffer circulaire.
        Appelé à chaque frame du pipeline, avant la détection.
        Permet de capturer les frames AVANT l'événement pour les clips.
        """
        self._frame_buffer.append(frame.copy())

        # Continuer à remplir les clips en attente de frames post-événement
        for clip in self._pending_clips:
            clip["post_frames"].append(frame.copy())

        # Finaliser les clips qui ont assez de frames post-événement
        completed = [
            c for c in self._pending_clips
            if len(c["post_frames"]) >= self.POST_EVENT_FRAMES
        ]
        for clip in completed:
            self._save_clip_sync(clip)
            self._pending_clips.remove(clip)

    async def create_alert(
        self,
        event_type: str,
        frame: np.ndarray,
        person_ids: list[int],
        confidence: float,
        db_session,
        metadata: Optional[dict] = None,
    ) -> Optional[dict]:
        """
        Crée une alerte complète : image + clip vidéo + base de données.

        Args:
            event_type  : type d'événement (voir EventTypeEnum)
            frame       : frame courante au moment de l'événement
            person_ids  : IDs DeepSORT des personnes impliquées
            confidence  : score de confiance [0.0 - 1.0]
            db_session  : session SQLAlchemy async
            metadata    : données supplémentaires (angle, distance, etc.)

        Returns:
            Dictionnaire de l'alerte créée (pour le WebSocket)
        """
        # ── 1. Sauvegarder la capture image ───────────────────────
        image_filename = f"{event_type}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.png"
        image_path     = self._images_dir / image_filename

        try:
            cv2.imwrite(str(image_path), frame)
            logger.debug(f"Capture sauvegardée : {image_filename}")
        except Exception as e:
            logger.error(f"Erreur sauvegarde image : {e}")
            image_filename = None

        # ── 2. Démarrer l'enregistrement du clip vidéo ────────────
        video_filename = image_filename.replace(".png", ".mp4") if image_filename else None
        if video_filename:
            self._pending_clips.append({
                "filename":    video_filename,
                "pre_frames":  list(self._frame_buffer),   # Frames avant l'événement
                "post_frames": [],                          # Frames après (à venir)
            })

        # ── 3. Créer l'alerte en base de données ──────────────────
        try:
            from database.crud import create_alert

            alert_data = AlertCreate(
                event_type=EventTypeEnum(event_type),
                severity=EVENT_SEVERITY.get(event_type, SeverityEnum.MEDIUM),
                camera_id=self._camera_id,
                camera_name=self._camera_name,
                confidence=round(confidence, 3),
                person_ids=person_ids,
                image_path=image_filename,
                video_path=video_filename,
                metadata=metadata or {},
            )
            alert = await create_alert(db_session, alert_data)

            # ── 4. Diffuser via WebSocket ──────────────────────────
            alert_dict = {
                "id":          alert.id,
                "event_type":  alert.event_type.value,
                "severity":    alert.severity.value,
                "status":      alert.status.value,
                "camera_id":   alert.camera_id,
                "camera_name": alert.camera_name,
                "timestamp":   alert.timestamp.isoformat(),
                "confidence":  alert.confidence,
                "person_ids":  alert.person_ids,
                "image_path":  alert.image_path,
                "video_path":  alert.video_path,
            }

            if self._ws_broadcast:
                await self._ws_broadcast(alert_dict)

            logger.success(
                f"Alerte créée : [{event_type.upper()}] "
                f"caméra={self._camera_name} "
                f"confiance={confidence:.0%}"
            )
            return alert_dict

        except Exception as e:
            logger.error(f"Erreur création alerte : {e}")
            return None

    def _save_clip_sync(self, clip: dict) -> None:
        """
        Sauvegarde le clip vidéo MP4 (appel synchrone depuis le thread vidéo).
        Combine les frames pré et post événement en un seul fichier.
        """
        try:
            all_frames = clip["pre_frames"] + clip["post_frames"]
            if not all_frames:
                return

            video_path = self._videos_dir / clip["filename"]
            h, w = all_frames[0].shape[:2]

            # Codec MP4V (compatible Windows et Linux)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 10.0, (w, h))

            for frame in all_frames:
                writer.write(frame)
            writer.release()

            logger.debug(f"Clip vidéo sauvegardé : {clip['filename']} ({len(all_frames)} frames)")

        except Exception as e:
            logger.error(f"Erreur sauvegarde clip : {e}")

    def flush_pending_clips(self) -> None:
        """
        Force la sauvegarde des clips en attente.
        Appelé lors de l'arrêt de la caméra.
        """
        for clip in self._pending_clips:
            self._save_clip_sync(clip)
        self._pending_clips.clear()
        logger.debug("Clips en attente sauvegardés")