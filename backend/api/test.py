# ──────────────────────────────────────────────────────────────────────────────
# api/test.py
#
# Endpoints pour tester le pipeline IA sur une vidéo uploadée.
# Permet de valider tous les UCs sans avoir besoin de personnes réelles.
#
# Endpoints :
#   POST /test/upload         → upload + analyse vidéo, retourne les alertes
#   GET  /test/status/{job_id} → progression de l'analyse
#   GET  /test/jobs            → liste des analyses récentes
# ──────────────────────────────────────────────────────────────────────────────

import asyncio
import uuid
import time
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from loguru import logger

from config.settings import settings, thresholds
from detectors.yolo_detector import YOLODetector
from detectors.pose_analyzer import PoseAnalyzer
from detectors.object_tracker import ObjectTracker
from detectors.zone_monitor import ZoneMonitor
from detectors.person_classifier import PersonClassifier
from detectors.behavior_lstm import BehaviorLSTM
from detectors.crowd_analyzer import CrowdAnalyzer
from detectors.trajectory_analyzer import TrajectoryAnalyzer

router = APIRouter(prefix="/test", tags=["test"])

# ─── Stockage des jobs en mémoire ─────────────────────────────
# En production on utiliserait Redis, ici un dict suffit
_jobs: dict[str, dict] = {}

# Dossier temporaire pour les vidéos uploadées
UPLOAD_DIR = Path("storage/test_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Taille max : 200 Mo
MAX_FILE_SIZE = 200 * 1024 * 1024


# ══════════════════════════════════════════════════════════════
# Endpoints
# ══════════════════════════════════════════════════════════════

@router.post("/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    enabled_ucs: str = Form(default="all"),  # "all" ou "uc2,uc5,uc8"
):
    """
    Upload une vidéo et lance l'analyse IA en arrière-plan.

    Args:
        file        : fichier vidéo (MP4, AVI, MKV, MOV)
        enabled_ucs : cas d'utilisation à activer ("all" ou "uc2,uc5,uc8")

    Returns:
        job_id pour suivre la progression via GET /test/status/{job_id}
    """
    # ── Validation ────────────────────────────────────────────
    allowed_extensions = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Format non supporté : {ext}. Formats acceptés : {', '.join(allowed_extensions)}"
        )

    # ── Sauvegarder le fichier ─────────────────────────────────
    job_id   = str(uuid.uuid4())
    video_path = UPLOAD_DIR / f"{job_id}{ext}"

    try:
        content = await file.read()
        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(status_code=400, detail="Fichier trop volumineux (max 200 Mo)")

        video_path.write_bytes(content)
        logger.info(f"Vidéo uploadée : {file.filename} ({len(content) / 1024 / 1024:.1f} Mo)")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur upload : {e}")

    # ── Créer le job ──────────────────────────────────────────
    _jobs[job_id] = {
        "id":           job_id,
        "filename":     file.filename,
        "status":       "pending",      # pending → running → done / error
        "progress":     0,              # 0 – 100
        "total_frames": 0,
        "processed":    0,
        "alerts":       [],
        "stats":        {},
        "error":        None,
        "created_at":   time.time(),
        "duration_s":   None,
    }

    # ── Lancer l'analyse en arrière-plan ──────────────────────
    ucs = _parse_ucs(enabled_ucs)
    background_tasks.add_task(_analyze_video, job_id, str(video_path), ucs)

    return {"job_id": job_id, "status": "pending", "filename": file.filename}


@router.get("/status/{job_id}")
async def get_job_status(job_id: str):
    """Retourne la progression et les résultats d'une analyse."""
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job introuvable")
    return job


@router.get("/jobs")
async def list_jobs():
    """Retourne les 20 analyses les plus récentes."""
    jobs = sorted(_jobs.values(), key=lambda j: j["created_at"], reverse=True)
    return jobs[:20]


@router.delete("/jobs/{job_id}")
async def delete_job(job_id: str):
    """Supprime un job et sa vidéo temporaire."""
    job = _jobs.pop(job_id, None)
    if not job:
        raise HTTPException(status_code=404, detail="Job introuvable")

    # Supprimer le fichier vidéo
    for ext in [".mp4", ".avi", ".mkv", ".mov", ".webm"]:
        p = UPLOAD_DIR / f"{job_id}{ext}"
        if p.exists():
            p.unlink()

    return {"message": "Job supprimé"}


# ══════════════════════════════════════════════════════════════
# Analyse en arrière-plan
# ══════════════════════════════════════════════════════════════

async def _analyze_video(job_id: str, video_path: str, enabled_ucs: set[str]) -> None:
    """
    Analyse complète d'une vidéo avec tous les détecteurs activés.
    Tourne en arrière-plan — met à jour _jobs[job_id] en temps réel.
    """
    job = _jobs[job_id]
    job["status"] = "running"
    start_time    = time.time()

    # Initialiser les détecteurs
    yolo       = YOLODetector()
    pose       = PoseAnalyzer()
    obj_tracker = ObjectTracker()
    zone_monitor = ZoneMonitor()
    classifier = PersonClassifier()
    lstm       = BehaviorLSTM()
    crowd      = CrowdAnalyzer()
    traj       = TrajectoryAnalyzer()

    try:
        # Charger les modèles
        job["status"] = "loading_models"
        yolo.load()
        pose.load()
        lstm.load()
        job["status"] = "running"

        # Ouvrir la vidéo
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Impossible d'ouvrir la vidéo : {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_video    = cap.get(cv2.CAP_PROP_FPS) or 25
        frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        job["total_frames"] = total_frames
        job["video_info"]   = {
            "fps":      round(fps_video, 1),
            "width":    frame_w,
            "height":   frame_h,
            "duration": round(total_frames / fps_video, 1) if fps_video > 0 else 0,
        }

        alerts       = []
        frame_count  = 0
        alert_counts = {uc: 0 for uc in [
            "fall", "loitering", "crowd", "abandoned",
            "child_alone", "fight", "intrusion", "panic", "following"
        ]}

        # Traiter 1 frame sur N pour accélérer (ex : 1 sur 3 = ~10 FPS si vidéo à 30)
        skip = max(1, int(fps_video / 10))

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Sauter des frames pour accélérer
            if frame_count % skip != 0:
                continue

            # Redimensionner
            frame = cv2.resize(frame, (640, 480))

            # ── Pipeline ──────────────────────────────────────
            persons, objects = yolo.detect(frame)

            if persons or objects:
                pose_results, fallen_ids = pose.analyze(frame, persons)

                # UC2 — Chute
                if "uc2" in enabled_ucs or "all" in enabled_ucs:
                    for tid in fallen_ids:
                        ts = frame_count / fps_video
                        alerts.append(_make_alert("fall", ts, [tid], 0.90, frame_count))
                        alert_counts["fall"] += 1

                # UC5 — Bagage abandonné
                if "uc5" in enabled_ucs or "all" in enabled_ucs:
                    abandoned = obj_tracker.update(objects, persons, 640, 480)
                    for _ in abandoned:
                        ts = frame_count / fps_video
                        alerts.append(_make_alert("abandoned", ts, [], 0.80, frame_count))
                        alert_counts["abandoned"] += 1

                # UC4 — Attroupement
                if ("uc4" in enabled_ucs or "all" in enabled_ucs) and len(persons) >= 4:
                    crowd_alert, panic_alert = crowd.update(persons, 640, 480)
                    if crowd_alert:
                        ts = frame_count / fps_video
                        alerts.append(_make_alert("crowd", ts,
                                                  [p.track_id for p in persons], 0.75, frame_count))
                        alert_counts["crowd"] += 1
                    # UC9 — Panique
                    if ("uc9" in enabled_ucs or "all" in enabled_ucs) and panic_alert:
                        ts = frame_count / fps_video
                        alerts.append(_make_alert("panic", ts,
                                                  [p.track_id for p in persons], 0.85, frame_count))
                        alert_counts["panic"] += 1

                # UC10 — Filature
                if "uc10" in enabled_ucs or "all" in enabled_ucs:
                    pairs = traj.update(persons, 640, 480)
                    for follower, target in pairs:
                        ts = frame_count / fps_video
                        alerts.append(_make_alert("following", ts,
                                                  [follower, target], 0.78, frame_count))
                        alert_counts["following"] += 1

                # UC6 — Enfant seul
                if "uc6" in enabled_ucs or "all" in enabled_ucs:
                    classifications = classifier.classify_persons(persons, pose_results, 480, 640)
                    for cid in classifier.detect_child_alone(classifications):
                        ts = frame_count / fps_video
                        alerts.append(_make_alert("child_alone", ts, [cid], 0.70, frame_count))
                        alert_counts["child_alone"] += 1

                # LSTM — UC3, UC7
                if "uc3" in enabled_ucs or "uc7" in enabled_ucs or "all" in enabled_ucs:
                    event_map = {1: "loitering", 2: "fight", 3: "fall", 4: "panic"}
                    for pred in lstm.update(pose_results):
                        et = event_map.get(pred.behavior_class)
                        if et:
                            ts = frame_count / fps_video
                            alerts.append(_make_alert(et, ts, [pred.track_id],
                                                      pred.confidence, frame_count))
                            alert_counts[et] += 1

            # ── Mise à jour progression ────────────────────────
            if total_frames > 0:
                job["progress"]  = min(99, int(frame_count / total_frames * 100))
            job["processed"] = frame_count
            job["alerts"]    = alerts

            # Céder le contrôle périodiquement pour ne pas bloquer FastAPI
            if frame_count % 50 == 0:
                await asyncio.sleep(0)

        cap.release()

        # ── Résultats finaux ───────────────────────────────────
        duration = time.time() - start_time
        job.update({
            "status":     "done",
            "progress":   100,
            "alerts":     alerts,
            "stats": {
                "total_alerts":   len(alerts),
                "by_type":        {k: v for k, v in alert_counts.items() if v > 0},
                "frames_analyzed": frame_count,
                "analysis_time":  round(duration, 1),
                "speed_factor":   round((total_frames / fps_video) / duration, 1)
                                  if duration > 0 and fps_video > 0 else 0,
            },
            "duration_s": round(duration, 1),
        })

        logger.success(
            f"Analyse terminée : {len(alerts)} alertes en {duration:.1f}s "
            f"({frame_count} frames)"
        )

    except Exception as e:
        logger.error(f"Erreur analyse vidéo {job_id} : {e}")
        job["status"] = "error"
        job["error"]  = str(e)

    finally:
        # Libérer les modèles
        try:
            yolo.unload()
            pose.unload()
            lstm.unload()
        except Exception:
            pass

        # Supprimer la vidéo temporaire après analyse
        try:
            Path(video_path).unlink(missing_ok=True)
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════
# Utilitaires
# ══════════════════════════════════════════════════════════════

def _make_alert(
    event_type: str,
    timestamp_s: float,
    person_ids: list[int],
    confidence: float,
    frame_number: int,
) -> dict:
    """Crée un objet alerte simplifié pour les résultats de test."""
    return {
        "event_type":   event_type,
        "timestamp_s":  round(timestamp_s, 2),
        "frame":        frame_number,
        "person_ids":   person_ids,
        "confidence":   round(confidence, 2),
        "time_label":   _format_time(timestamp_s),
    }


def _format_time(seconds: float) -> str:
    """Formate un timestamp en MM:SS."""
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def _parse_ucs(ucs_str: str) -> set[str]:
    """Parse la chaîne des UCs activés."""
    if ucs_str.lower() == "all":
        return {"all"}
    return {uc.strip().lower() for uc in ucs_str.split(",")}