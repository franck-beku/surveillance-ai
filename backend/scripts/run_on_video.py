# ──────────────────────────────────────────────────────────────────────────────
# scripts/run_on_video.py
#
# Teste le pipeline complet sur un fichier vidéo local ou une webcam.
# Fonctionne sans démarrer le serveur FastAPI — idéal pour le développement
# et la validation des détecteurs.
#
# Usage :
#   python scripts/run_on_video.py                          # Webcam
#   python scripts/run_on_video.py --source video.mp4       # Fichier vidéo
#   python scripts/run_on_video.py --source 0 --save        # Sauvegarder le résultat
#   python scripts/run_on_video.py --source video.mp4 --no-display  # Sans fenêtre
#
# Touches pendant l'exécution :
#   q → quitter
#   p → pause/reprise
#   s → capture manuelle
# ──────────────────────────────────────────────────────────────────────────────

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger


def parse_args():
    parser = argparse.ArgumentParser(description="Test du pipeline sur une vidéo")
    parser.add_argument("--source",     type=str,  default="0",
                        help="Source vidéo : 0 (webcam), chemin vers fichier")
    parser.add_argument("--save",       action="store_true",
                        help="Sauvegarder la vidéo annotée")
    parser.add_argument("--output",     type=str,  default="output_annotated.mp4",
                        help="Chemin de sortie si --save")
    parser.add_argument("--no-display", action="store_true",
                        help="Désactiver la fenêtre d'affichage (mode headless)")
    parser.add_argument("--fps",        type=int,  default=10,
                        help="FPS de traitement cible")
    parser.add_argument("--width",      type=int,  default=640,
                        help="Largeur de traitement")
    parser.add_argument("--height",     type=int,  default=480,
                        help="Hauteur de traitement")
    return parser.parse_args()


def run_pipeline(args) -> None:
    """
    Boucle principale : capture → pipeline IA → affichage.
    Version standalone sans FastAPI ni base de données.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        logger.error("OpenCV non installé — pip install opencv-python")
        return

    # ── Importer les détecteurs ───────────────────────────────
    try:
        from detectors.yolo_detector    import YOLODetector
        from detectors.pose_analyzer    import PoseAnalyzer
        from detectors.object_tracker   import ObjectTracker
        from detectors.zone_monitor     import ZoneMonitor
        from detectors.person_classifier import PersonClassifier
        from detectors.behavior_lstm    import BehaviorLSTM
        from detectors.crowd_analyzer   import CrowdAnalyzer
        from detectors.trajectory_analyzer import TrajectoryAnalyzer
        from core.frame_annotator       import FrameAnnotator
    except ImportError as e:
        logger.error(f"Import échoué : {e}")
        return

    # ── Ouvrir la source vidéo ────────────────────────────────
    source = int(args.source) if args.source.isdigit() else args.source
    cap    = cv2.VideoCapture(source)

    if not cap.isOpened():
        logger.error(f"Impossible d'ouvrir : {args.source}")
        return

    logger.success(f"Source ouverte : {args.source}")

    # ── Initialiser les détecteurs ────────────────────────────
    logger.info("Chargement des modèles (peut prendre quelques secondes)...")

    yolo       = YOLODetector()
    pose       = PoseAnalyzer()
    obj_tracker = ObjectTracker()
    classifier = PersonClassifier()
    lstm       = BehaviorLSTM()
    crowd      = CrowdAnalyzer()
    traj       = TrajectoryAnalyzer()
    annotator  = FrameAnnotator()

    # Charger les modèles disponibles
    try:
        yolo.load()
        logger.success("YOLOv8 + DeepSORT chargés")
    except Exception as e:
        logger.warning(f"YOLOv8 non disponible : {e}")

    try:
        pose.load()
        logger.success("MediaPipe chargé")
    except Exception as e:
        logger.warning(f"MediaPipe non disponible : {e}")

    try:
        lstm.load()
        logger.success("LSTM chargé")
    except Exception as e:
        logger.warning(f"LSTM non disponible : {e}")

    # ── Enregistrement vidéo ──────────────────────────────────
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            args.output, fourcc, float(args.fps),
            (args.width, args.height)
        )
        logger.info(f"Enregistrement vers : {args.output}")

    # ── Variables de suivi ────────────────────────────────────
    frame_count   = 0
    active_alerts = {}      # {track_id: event_type}
    paused        = False

    fps_timer  = time.time()
    fps_frames = 0
    current_fps = 0.0

    frame_interval = 1.0 / args.fps

    logger.info("Démarrage — touches : [q]=quitter [p]=pause [s]=capture")

    try:
        while True:
            loop_start = time.time()

            if paused:
                if not args.no_display:
                    key = cv2.waitKey(30) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('p'):
                        paused = False
                continue

            # ── Capture ───────────────────────────────────────
            ret, frame = cap.read()
            if not ret:
                # Fin du fichier → boucler
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                logger.info("Fin de la vidéo — boucle")
                continue

            frame = cv2.resize(frame, (args.width, args.height))
            frame_h, frame_w = frame.shape[:2]
            frame_count += 1

            # ── Pipeline IA ───────────────────────────────────
            persons, objects = [], []
            pose_results     = []
            fallen_ids       = []

            if yolo.is_loaded:
                persons, objects = yolo.detect(frame)

            if pose.is_loaded and persons:
                pose_results, fallen_ids = pose.analyze(frame, persons)

            # UC2 — Chute
            for tid in fallen_ids:
                active_alerts[tid] = "fall"
                logger.warning(f"⚠ CHUTE détectée : personne #{tid}")

            # UC5 — Bagage abandonné
            abandoned = obj_tracker.update(objects, persons, frame_w, frame_h)
            for _ in abandoned:
                logger.warning("⚠ BAGAGE ABANDONNÉ détecté")

            # UC4 + UC9 — Foule et panique
            if len(persons) >= 2:
                crowd_alert, panic_alert = crowd.update(persons, frame_w, frame_h)
                if crowd_alert:
                    logger.warning("⚠ ATTROUPEMENT suspect détecté")
                if panic_alert:
                    logger.warning("⚠ MOUVEMENT DE PANIQUE détecté")

            # UC6 — Enfant seul
            if persons and pose_results:
                classifications = classifier.classify_persons(
                    persons, pose_results, frame_h, frame_w
                )
                alone_ids = classifier.detect_child_alone(classifications)
                for cid in alone_ids:
                    active_alerts[cid] = "child_alone"
                    logger.warning(f"⚠ ENFANT SEUL : personne #{cid}")

            # UC10 — Filature
            if len(persons) >= 2:
                pairs = traj.update(persons, frame_w, frame_h)
                for follower, target in pairs:
                    active_alerts[follower] = "following"
                    logger.warning(f"⚠ FILATURE : #{follower} suit #{target}")

            # LSTM — Comportements (errance, violence, panique)
            if lstm.is_loaded and pose_results:
                predictions = lstm.update(pose_results)
                event_map = {1: "loitering", 2: "fight", 3: "fall", 4: "panic"}
                for pred in predictions:
                    event = event_map.get(pred.behavior_class)
                    if event:
                        active_alerts[pred.track_id] = event
                        logger.warning(
                            f"⚠ LSTM : {pred.behavior_name.upper()} "
                            f"personne #{pred.track_id} "
                            f"({pred.confidence:.0%})"
                        )

            # Nettoyer les alertes des personnes disparues
            active_ids    = {p.track_id for p in persons}
            active_alerts = {k: v for k, v in active_alerts.items() if k in active_ids}

            # ── FPS ───────────────────────────────────────────
            fps_frames += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                current_fps = fps_frames / elapsed
                fps_frames  = 0
                fps_timer   = time.time()

            # ── Annotation ────────────────────────────────────
            annotated = annotator.annotate(
                frame.copy(), persons, active_alerts, [], current_fps
            )

            # Overlay info
            cv2.putText(
                annotated,
                f"Frame {frame_count} | {len(persons)} personne(s)",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1, cv2.LINE_AA
            )

            # ── Affichage ─────────────────────────────────────
            if not args.no_display:
                cv2.imshow("Surveillance AI — Pipeline", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('p'):
                    paused = True
                    logger.info("Pause — appuyez sur [p] pour reprendre")
                elif key == ord('s'):
                    capture_path = f"capture_{frame_count}.png"
                    cv2.imwrite(capture_path, annotated)
                    logger.info(f"Capture sauvegardée : {capture_path}")

            # ── Enregistrement ────────────────────────────────
            if writer:
                writer.write(annotated)

            # ── Respecter le FPS cible ────────────────────────
            sleep_time = frame_interval - (time.time() - loop_start)
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("Interruption clavier")

    finally:
        # ── Nettoyage ─────────────────────────────────────────
        cap.release()
        if writer:
            writer.release()
            logger.success(f"Vidéo annotée sauvegardée : {args.output}")
        if not args.no_display:
            cv2.destroyAllWindows()

        yolo.unload()
        pose.unload()

        logger.info(f"Terminé — {frame_count} frames analysées")


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(args)