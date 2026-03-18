# ──────────────────────────────────────────────────────────────────────────────
# core/video_processor.py
#
# Orchestrateur principal du pipeline IA.
# Coordonne tous les détecteurs pour analyser un flux vidéo en temps réel.
#
# Pipeline complet par frame :
#   1. OpenCV   → capture et redimensionnement de la frame
#   2. YOLOv8   → détection des personnes et objets
#   3. Tracker  → tracking IoU (IDs persistants entre frames)
#   4. MediaPipe → analyse de posture (keypoints squelette)
#   5. Détecteurs → chute, bagage, zone, enfant, foule, trajectoire
#   6. LSTM     → classification comportementale (errance, violence, panique)
#   7. Alertes  → création et diffusion si événement détecté
#   8. Stream   → frame annotée encodée en JPEG pour le frontend MJPEG
# ──────────────────────────────────────────────────────────────────────────────

import asyncio
import threading
import time
from typing import Optional, Callable

import cv2
import numpy as np
from loguru import logger

from config.settings import settings, thresholds
from core.alert_manager import AlertManager
from core.frame_annotator import FrameAnnotator
from detectors.yolo_detector import YOLODetector
from detectors.pose_analyzer import PoseAnalyzer
from detectors.object_tracker import ObjectTracker
from detectors.zone_monitor import ZoneMonitor, ZoneDefinition
from detectors.person_classifier import PersonClassifier
from detectors.behavior_lstm import BehaviorLSTM
from detectors.crowd_analyzer import CrowdAnalyzer
from detectors.trajectory_analyzer import TrajectoryAnalyzer


class VideoProcessor:
    """
    Analyse un flux vidéo en temps réel en orchestrant tous les détecteurs.

    Un VideoProcessor est créé par caméra et tourne dans son propre thread
    (géré par CameraManager).

    État interne :
        - running    : le thread est actif
        - fps        : FPS courant mesuré
        - frame_jpeg : dernière frame annotée encodée en JPEG (pour MJPEG)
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
        self._camera_id   = camera_id
        self._camera_name = camera_name
        self._source      = source
        self._zones       = zones or []

        # ── État du processeur ─────────────────────────────────────
        self.running: bool     = False
        self.fps: float        = 0.0
        self.frame_count: int  = 0
        self.frame_jpeg: bytes = b""

        # Alertes actives par personne (pour les overlays visuels)
        self._active_alerts: dict[int, str] = {}

        # ── Instanciation des détecteurs ───────────────────────────
        self._yolo         = YOLODetector()
        self._pose         = PoseAnalyzer()
        self._obj_tracker  = ObjectTracker()
        self._zone_monitor = ZoneMonitor()
        self._classifier   = PersonClassifier()
        self._lstm         = BehaviorLSTM()
        self._crowd        = CrowdAnalyzer()
        self._trajectory   = TrajectoryAnalyzer()
        self._annotator    = FrameAnnotator()
        self._alert_mgr    = AlertManager(camera_id, camera_name, ws_broadcast)

        # ── Configuration des zones ────────────────────────────────
        if self._zones:
            self._zone_monitor.set_zones(self._zones)

        # ── Paramètres de performance ──────────────────────────────
        perf = thresholds.performance
        self._target_fps     = perf.get("target_fps", 10)
        self._process_width  = perf.get("process_width", 640)
        self._process_height = perf.get("process_height", 480)

        # Factory de session DB (optionnel)
        self._db_factory = db_session_factory

        # Référence à la boucle asyncio du thread principal FastAPI
        # Stockée au démarrage pour run_coroutine_threadsafe
        self._main_loop: Optional[asyncio.AbstractEventLoop] = None

        logger.info(f"VideoProcessor créé : {camera_name} ({source})")

    def load_models(self) -> None:
        """
        Charge tous les modèles de deep learning.
        Appelé une seule fois au démarrage du thread.
        """
        logger.info(f"[{self._camera_name}] Chargement des modèles...")
        self._yolo.load()
        self._pose.load()
        self._lstm.load()
        logger.success(f"[{self._camera_name}] Modèles chargés")

    def unload_models(self) -> None:
        """Libère tous les modèles de la mémoire."""
        self._yolo.unload()
        self._pose.unload()
        self._lstm.unload()
        self._alert_mgr.flush_pending_clips()
        logger.info(f"[{self._camera_name}] Modèles déchargés")

    def update_zones(self, zones: list[ZoneDefinition]) -> None:
        """Met à jour les zones interdites à la volée (sans redémarrer)."""
        self._zones = zones
        self._zone_monitor.set_zones(zones)
        logger.info(f"[{self._camera_name}] Zones mises à jour : {len(zones)} zone(s)")

    def set_main_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """
        Enregistre la boucle asyncio du thread principal FastAPI.
        Appelé depuis api/cameras.py au démarrage de la caméra.
        Permet à run_coroutine_threadsafe de fonctionner depuis le thread vidéo.
        """
        self._main_loop = loop

    def run(self) -> None:
        """
        Boucle principale du thread vidéo.
        Capture et analyse les frames en continu jusqu'à self.running = False.
        Cette méthode est bloquante — elle doit tourner dans un thread dédié.
        """
        self.running = True

        # Tenter de récupérer la boucle asyncio du thread principal
        # au démarrage du thread vidéo
        if self._main_loop is None:
            try:
                self._main_loop = asyncio.get_event_loop()
            except RuntimeError:
                pass

        source = int(self._source) if self._source.isdigit() else self._source
        cap    = cv2.VideoCapture(source)

        if not cap.isOpened():
            logger.error(f"[{self._camera_name}] Impossible d'ouvrir : {self._source}")
            self.running = False
            return

        logger.success(f"[{self._camera_name}] Flux vidéo ouvert")
        self.load_models()

        fps_start      = time.time()
        fps_frames     = 0
        frame_interval = 1.0 / self._target_fps

        try:
            while self.running:
                loop_start = time.time()

                # ── Capture ───────────────────────────────────────
                ret, frame = cap.read()
                if not ret:
                    logger.warning(f"[{self._camera_name}] Frame invalide — boucle")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                # ── Redimensionner ────────────────────────────────
                frame    = cv2.resize(frame, (self._process_width, self._process_height))
                frame_h, frame_w = frame.shape[:2]

                # Buffer pour les clips vidéo
                self._alert_mgr.push_frame(frame)

                # ── Pipeline de détection ─────────────────────────
                self._process_frame(frame, frame_w, frame_h)

                # ── Annotation et encodage MJPEG ──────────────────
                annotated = self._annotator.annotate(
                    frame.copy(),
                    persons=getattr(self, "_last_persons", []),
                    active_alerts=self._active_alerts,
                    zones=self._zones,
                    fps=self.fps,
                )
                _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
                self.frame_jpeg = jpeg.tobytes()

                # ── FPS ───────────────────────────────────────────
                fps_frames   += 1
                self.frame_count += 1
                elapsed = time.time() - fps_start
                if elapsed >= 1.0:
                    self.fps   = fps_frames / elapsed
                    fps_frames = 0
                    fps_start  = time.time()

                # ── Respecter le FPS cible ────────────────────────
                sleep_time = frame_interval - (time.time() - loop_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)

        except Exception as e:
            logger.exception(f"[{self._camera_name}] Erreur boucle vidéo : {e}")
        finally:
            cap.release()
            self.unload_models()
            self.running = False
            logger.info(f"[{self._camera_name}] Thread vidéo arrêté")

    def _process_frame(self, frame: np.ndarray, frame_w: int, frame_h: int) -> None:
        """Exécute le pipeline complet sur une frame."""

        # ── Détection YOLOv8 + Tracking ───────────────────────────
        persons, objects = self._yolo.detect(frame)
        self._last_persons = persons

        if not persons and not objects:
            self._active_alerts.clear()
            return

        # ── Analyse de posture ────────────────────────────────────
        pose_results, fallen_ids = self._pose.analyze(frame, persons)

        # UC2 — Chute
        for track_id in fallen_ids:
            self._trigger_alert("fall", frame, [track_id], 0.90,
                                {"source": "pose_analyzer"})
            self._active_alerts[track_id] = "fall"

        # UC5 — Bagage abandonné
        abandoned_ids = self._obj_tracker.update(objects, persons, frame_w, frame_h)
        for obj_id in abandoned_ids:
            info = self._obj_tracker.get_candidate_info(obj_id)
            self._trigger_alert("abandoned", frame, [], 0.80,
                                {"object_class": info.class_name if info else "unknown"})

        # UC8 — Zones interdites
        intrusions = self._zone_monitor.update_normalized(persons, frame_w, frame_h)
        for person_id, zone_id in intrusions:
            zone_names = self._zone_monitor.get_zone_names()
            self._trigger_alert("intrusion", frame, [person_id], 0.95,
                                {"zone_id": zone_id, "zone_name": zone_names.get(zone_id)})
            self._active_alerts[person_id] = "intrusion"

        # UC4 + UC9 — Foule et panique
        crowd_alert, panic_alert = self._crowd.update(persons, frame_w, frame_h)
        if crowd_alert:
            self._trigger_alert("crowd", frame, [p.track_id for p in persons], 0.75, {})
        if panic_alert:
            self._trigger_alert("panic", frame, [p.track_id for p in persons], 0.85, {})

        # UC10 — Filature
        for follower_id, target_id in self._trajectory.update(persons, frame_w, frame_h):
            self._trigger_alert("following", frame, [follower_id, target_id], 0.78, {})
            self._active_alerts[follower_id] = "following"

        # UC6 — Enfant seul
        classifications = self._classifier.classify_persons(
            persons, pose_results, frame_h, frame_w
        )
        for child_id in self._classifier.detect_child_alone(classifications):
            self._trigger_alert("child_alone", frame, [child_id], 0.70, {})
            self._active_alerts[child_id] = "child_alone"

        # LSTM — UC3 errance, UC7 bagarre, UC9 panique
        for pred in self._lstm.update(pose_results):
            event_map  = {1: "loitering", 2: "fight", 3: "fall", 4: "panic"}
            event_type = event_map.get(pred.behavior_class)
            if event_type:
                self._trigger_alert(event_type, frame, [pred.track_id],
                                    pred.confidence,
                                    {"source": "lstm", "behavior": pred.behavior_name})
                self._active_alerts[pred.track_id] = event_type

    def _trigger_alert(
        self,
        event_type: str,
        frame: np.ndarray,
        person_ids: list[int],
        confidence: float,
        metadata: dict,
    ) -> None:
        """
        Déclenche une alerte de manière non-bloquante.

        Stratégie pour récupérer la boucle asyncio depuis un thread synchrone :
          1. Utiliser self._main_loop si déjà enregistrée
          2. Sinon parcourir les threads actifs pour trouver la boucle FastAPI
          3. Si introuvable → log en mode dégradé (pas de sauvegarde DB)
        """
        # Dessiner la bannière d'alerte sur la frame
        self._annotator.draw_alert_banner(frame, event_type, confidence)

        if not self._db_factory:
            logger.warning(
                f"[ALERTE] {event_type.upper()} "
                f"personnes={person_ids} conf={confidence:.0%}"
            )
            return

        try:
            loop = self._main_loop

            # Si la boucle n'est pas encore enregistrée, la chercher
            if loop is None or not loop.is_running():
                # Parcourir les threads pour trouver la boucle asyncio FastAPI
                for t in threading.enumerate():
                    if hasattr(t, '_loop') and t._loop is not None:
                        candidate = t._loop
                        if candidate.is_running():
                            loop = candidate
                            self._main_loop = loop  # Mettre en cache
                            break

            if loop and loop.is_running():
                # Planifier la coroutine dans la boucle FastAPI sans bloquer
                asyncio.run_coroutine_threadsafe(
                    self._create_alert_async(
                        event_type, frame, person_ids, confidence, metadata
                    ),
                    loop,
                )
            else:
                logger.debug(
                    f"Alerte simulée : {event_type} "
                    "(boucle asyncio introuvable — alerte non sauvegardée)"
                )

        except Exception as e:
            logger.debug(f"Alerte simulée : {event_type} — {e}")

    async def _create_alert_async(
        self,
        event_type: str,
        frame: np.ndarray,
        person_ids: list[int],
        confidence: float,
        metadata: dict,
    ) -> None:
        """Crée l'alerte en base de données de manière asynchrone."""
        try:
            async with self._db_factory() as session:
                await self._alert_mgr.create_alert(
                    event_type=event_type,
                    frame=frame,
                    person_ids=person_ids,
                    confidence=confidence,
                    db_session=session,
                    metadata=metadata,
                )
        except Exception as e:
            logger.error(f"Erreur création alerte async : {e}")

    def stop(self) -> None:
        """Arrête proprement la boucle vidéo."""
        self.running = False
        logger.info(f"[{self._camera_name}] Arrêt demandé")