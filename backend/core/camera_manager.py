# ──────────────────────────────────────────────────────────────────────────────
# core/camera_manager.py
#
# Gestionnaire des caméras actives.
# Lance et arrête un thread Python dédié par caméra.
#
# Architecture multi-thread :
#   Thread principal (FastAPI) ←→ CameraManager ←→ Thread caméra 1
#                                               ←→ Thread caméra 2
#                                               ←→ Thread caméra N
#
# Chaque thread contient un VideoProcessor indépendant avec ses propres
# modèles chargés en mémoire. Les threads communiquent via :
#   - frame_jpeg : buffer partagé pour le streaming MJPEG
#   - ws_broadcast : callback async pour les alertes WebSocket
# ──────────────────────────────────────────────────────────────────────────────

import threading
from typing import Optional, Callable
from loguru import logger

from core.video_processor import VideoProcessor
from detectors.zone_monitor import ZoneDefinition


class CameraThread:
    """
    Encapsule un thread Python et son VideoProcessor associé.
    Gère le cycle de vie complet : démarrage → analyse → arrêt.
    """

    def __init__(
        self,
        camera_id: str,
        camera_name: str,
        source: str,
        ws_broadcast: Optional[Callable] = None,
        db_session_factory=None,
        zones: Optional[list[ZoneDefinition]] = None,
    ):
        self.camera_id = camera_id

        # Créer le processeur vidéo
        self.processor = VideoProcessor(
            camera_id=camera_id,
            camera_name=camera_name,
            source=source,
            ws_broadcast=ws_broadcast,
            db_session_factory=db_session_factory,
            zones=zones,
        )

        # Thread dédié — daemon=True pour qu'il s'arrête avec le processus principal
        self._thread = threading.Thread(
            target=self.processor.run,
            name=f"camera-{camera_id}",
            daemon=True,
        )

    def start(self) -> None:
        """Démarre le thread vidéo."""
        self._thread.start()
        logger.info(f"Thread caméra démarré : {self.camera_id}")

    def stop(self) -> None:
        """Signale l'arrêt et attend la fin du thread (max 5 secondes)."""
        self.processor.stop()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            logger.warning(f"Thread caméra {self.camera_id} ne répond pas après 5s")

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    @property
    def frame_jpeg(self) -> bytes:
        """Dernière frame JPEG encodée — accès thread-safe (bytes est immutable)."""
        return self.processor.frame_jpeg

    @property
    def fps(self) -> float:
        return self.processor.fps

    @property
    def frame_count(self) -> int:
        return self.processor.frame_count


class CameraManager:
    """
    Singleton qui gère tous les threads de caméras actives.

    Utilisé par :
      - L'API REST (démarrer/arrêter une caméra)
      - L'API MJPEG (accéder à la dernière frame)
      - Le lifespan FastAPI (arrêt propre de tous les threads)

    Usage :
        manager = CameraManager()
        manager.start_camera(camera_id, name, source, ws_broadcast, db_factory)
        frame = manager.get_frame(camera_id)
        manager.stop_camera(camera_id)
        manager.stop_all()
    """

    def __init__(self):
        # Dictionnaire des threads actifs : camera_id → CameraThread
        self._threads: dict[str, CameraThread] = {}
        # Lock pour les accès concurrents au dictionnaire
        self._lock = threading.Lock()
        logger.info("CameraManager initialisé")

    def start_camera(
        self,
        camera_id: str,
        camera_name: str,
        source: str,
        ws_broadcast: Optional[Callable] = None,
        db_session_factory=None,
        zones: Optional[list[ZoneDefinition]] = None,
    ) -> bool:
        """
        Démarre l'analyse d'une caméra dans un thread dédié.

        Args:
            camera_id           : ID unique de la caméra (depuis la DB)
            camera_name         : nom affiché
            source              : source vidéo (0, rtsp://, chemin)
            ws_broadcast        : callback pour les alertes WebSocket
            db_session_factory  : factory pour les sessions SQLAlchemy
            zones               : zones interdites configurées

        Returns:
            True si démarré avec succès, False si déjà actif ou erreur
        """
        with self._lock:
            if camera_id in self._threads:
                logger.warning(f"Caméra {camera_id} déjà active")
                return False

            try:
                cam_thread = CameraThread(
                    camera_id=camera_id,
                    camera_name=camera_name,
                    source=source,
                    ws_broadcast=ws_broadcast,
                    db_session_factory=db_session_factory,
                    zones=zones,
                )
                cam_thread.start()
                self._threads[camera_id] = cam_thread
                logger.success(f"Caméra démarrée : {camera_name} (id={camera_id})")
                return True

            except Exception as e:
                logger.error(f"Erreur démarrage caméra {camera_id} : {e}")
                return False

    def stop_camera(self, camera_id: str) -> bool:
        """
        Arrête proprement le thread d'une caméra.

        Returns:
            True si arrêtée, False si introuvable
        """
        with self._lock:
            thread = self._threads.pop(camera_id, None)
            if not thread:
                logger.warning(f"Caméra {camera_id} introuvable ou déjà arrêtée")
                return False

            thread.stop()
            logger.info(f"Caméra arrêtée : {camera_id}")
            return True

    def stop_all(self) -> None:
        """
        Arrête proprement tous les threads actifs.
        Appelé lors du shutdown FastAPI (lifespan).
        """
        with self._lock:
            camera_ids = list(self._threads.keys())

        logger.info(f"Arrêt de {len(camera_ids)} caméra(s)...")
        for camera_id in camera_ids:
            self.stop_camera(camera_id)
        logger.success("Toutes les caméras arrêtées")

    def get_frame(self, camera_id: str) -> Optional[bytes]:
        """
        Retourne la dernière frame JPEG d'une caméra.
        Utilisé par l'endpoint MJPEG /video_feed/{camera_id}.

        Returns:
            Bytes JPEG ou None si caméra inactive / pas de frame
        """
        thread = self._threads.get(camera_id)
        if not thread or not thread.is_alive:
            return None
        frame = thread.frame_jpeg
        return frame if frame else None

    def get_status(self, camera_id: str) -> Optional[dict]:
        """
        Retourne le statut temps réel d'une caméra.
        Diffusé via WebSocket pour l'indicateur de connexion.
        """
        thread = self._threads.get(camera_id)
        if not thread:
            return None
        return {
            "camera_id":   camera_id,
            "active":      thread.is_alive,
            "fps":         round(thread.fps, 1),
            "frame_count": thread.frame_count,
        }

    def update_zones(
        self,
        camera_id: str,
        zones: list[ZoneDefinition],
    ) -> bool:
        """
        Met à jour les zones interdites d'une caméra active à la volée.
        Aucun redémarrage nécessaire.
        """
        thread = self._threads.get(camera_id)
        if not thread:
            return False
        thread.processor.update_zones(zones)
        return True

    def get_processor(self, camera_id: str) -> Optional[VideoProcessor]:
        """
        Retourne le VideoProcessor d'une caméra active.
        Utilisé par l'API pour passer la boucle asyncio au thread vidéo.
        """
        thread = self._threads.get(camera_id)
        if not thread:
            return None
        return thread.processor

    @property
    def active_cameras(self) -> list[str]:
        """Liste des IDs des caméras actuellement actives."""
        return list(self._threads.keys())

    @property
    def camera_count(self) -> int:
        return len(self._threads)


# ─── Instance globale du CameraManager ───────────────────────
# Partagée entre le lifespan FastAPI et les routes API
camera_manager = CameraManager()