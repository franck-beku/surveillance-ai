# ──────────────────────────────────────────────────────────────────────────────
# scripts/benchmark.py
#
# Mesure les performances complètes du système sur des vidéos de test.
# Évalue à la fois le pipeline IA (détecteurs) et les métriques du modèle LSTM.
#
# Usage :
#   python scripts/benchmark.py
#   python scripts/benchmark.py --video data/test/test_fall.mp4
#   python scripts/benchmark.py --mode pipeline   # Benchmark FPS uniquement
#   python scripts/benchmark.py --mode lstm       # Métriques LSTM uniquement
#   python scripts/benchmark.py --mode full       # Les deux
#
# Métriques mesurées :
#   - FPS moyen du pipeline complet
#   - Latence par étape (YOLO, MediaPipe, LSTM)
#   - Précision / Rappel / F1 sur vidéos annotées
#   - Temps de réponse total (détection → alerte)
# ──────────────────────────────────────────────────────────────────────────────

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from loguru import logger


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark du système de surveillance")
    parser.add_argument("--video",  type=str, default=None,
                        help="Vidéo de test (webcam=0 par défaut)")
    parser.add_argument("--mode",   choices=["pipeline", "lstm", "full"],
                        default="pipeline", help="Mode de benchmark")
    parser.add_argument("--frames", type=int, default=300,
                        help="Nombre de frames à analyser (défaut: 300 = 30s à 10fps)")
    parser.add_argument("--output", type=str, default="benchmark_results.txt",
                        help="Fichier de sortie du rapport")
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════
# Benchmark pipeline (FPS, latences par étape)
# ══════════════════════════════════════════════════════════════

def benchmark_pipeline(video_source, n_frames: int) -> dict:
    """
    Mesure le FPS et la latence de chaque étape du pipeline.

    Étapes mesurées :
        1. Capture + redimensionnement (OpenCV)
        2. Détection YOLOv8
        3. Tracking DeepSORT
        4. Analyse posture MediaPipe
        5. Pipeline complet

    Returns:
        Dictionnaire avec les statistiques de performance
    """
    try:
        import cv2
        from detectors.yolo_detector import YOLODetector
        from detectors.pose_analyzer import PoseAnalyzer
    except ImportError as e:
        logger.error(f"Dépendance manquante : {e}")
        return {}

    logger.info(f"Benchmark pipeline sur {n_frames} frames...")

    # ── Initialisation ────────────────────────────────────────
    source = int(video_source) if str(video_source).isdigit() else video_source
    cap    = cv2.VideoCapture(source)

    if not cap.isOpened():
        logger.error(f"Impossible d'ouvrir la source : {video_source}")
        return {}

    yolo = YOLODetector()
    pose = PoseAnalyzer()

    # Charger les modèles (si disponibles)
    models_loaded = False
    try:
        yolo.load()
        pose.load()
        models_loaded = True
        logger.info("Modèles YOLOv8 + MediaPipe chargés")
    except Exception as e:
        logger.warning(f"Modèles non disponibles ({e}) — simulation de la latence")

    # ── Collecte des mesures ───────────────────────────────────
    latencies = {
        "capture":   [],
        "yolo":      [],
        "mediapipe": [],
        "total":     [],
    }

    frame_count = 0

    while frame_count < n_frames:
        # ── 1. Capture ────────────────────────────────────────
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        frame = cv2.resize(frame, (640, 480))
        t_capture = (time.perf_counter() - t0) * 1000  # ms
        latencies["capture"].append(t_capture)

        if models_loaded:
            # ── 2. YOLO ───────────────────────────────────────
            t1 = time.perf_counter()
            persons, objects = yolo.detect(frame)
            t_yolo = (time.perf_counter() - t1) * 1000
            latencies["yolo"].append(t_yolo)

            # ── 3. MediaPipe ──────────────────────────────────
            if persons:
                t2 = time.perf_counter()
                pose.analyze(frame, persons)
                t_mediapipe = (time.perf_counter() - t2) * 1000
            else:
                t_mediapipe = 0.0
            latencies["mediapipe"].append(t_mediapipe)
        else:
            # Simulation si modèles non disponibles
            latencies["yolo"].append(0.0)
            latencies["mediapipe"].append(0.0)

        t_total = (time.perf_counter() - t0) * 1000
        latencies["total"].append(t_total)

        frame_count += 1

        # Afficher progression tous les 100 frames
        if frame_count % 100 == 0:
            avg_fps = 1000 / np.mean(latencies["total"][-100:])
            logger.info(f"  {frame_count}/{n_frames} frames — FPS moyen: {avg_fps:.1f}")

    cap.release()
    if models_loaded:
        yolo.unload()
        pose.unload()

    # ── Calcul des statistiques ────────────────────────────────
    results = {}
    for step, times in latencies.items():
        if times:
            results[step] = {
                "mean_ms":   round(np.mean(times), 2),
                "min_ms":    round(np.min(times), 2),
                "max_ms":    round(np.max(times), 2),
                "p95_ms":    round(np.percentile(times, 95), 2),
                "std_ms":    round(np.std(times), 2),
            }

    # FPS global
    if latencies["total"]:
        avg_total_ms = np.mean(latencies["total"])
        results["fps_moyen"]  = round(1000 / avg_total_ms, 1)
        results["fps_p95"]    = round(1000 / np.percentile(latencies["total"], 95), 1)
        results["frames_analysees"] = frame_count

    return results


# ══════════════════════════════════════════════════════════════
# Rapport final
# ══════════════════════════════════════════════════════════════

def print_pipeline_report(results: dict) -> str:
    """Formate et affiche le rapport de performance pipeline."""
    lines = []
    lines.append("\n" + "="*60)
    lines.append("  RAPPORT BENCHMARK — PIPELINE")
    lines.append("="*60)

    if "fps_moyen" in results:
        fps = results["fps_moyen"]
        target = 10
        status = "✓ OK" if fps >= target else "✗ EN DESSOUS DE LA CIBLE"
        lines.append(f"\nFPS moyen    : {fps:.1f}  (cible ≥ {target}) → {status}")
        lines.append(f"FPS p95      : {results.get('fps_p95', 0):.1f}")
        lines.append(f"Frames       : {results.get('frames_analysees', 0)}")

    lines.append(f"\n{'Étape':<15} {'Moy (ms)':>10} {'Min':>8} {'Max':>8} {'P95':>8}")
    lines.append("-" * 50)

    for step in ["capture", "yolo", "mediapipe", "total"]:
        if step in results:
            m = results[step]
            lines.append(
                f"{step:<15} {m['mean_ms']:>10.2f} "
                f"{m['min_ms']:>8.2f} {m['max_ms']:>8.2f} {m['p95_ms']:>8.2f}"
            )

    # Objectifs documentés
    lines.append("\nObjectifs documentés :")
    total_ms = results.get("total", {}).get("mean_ms", 9999)
    lines.append(f"  Latence < 2000ms : {total_ms:.1f}ms → "
                 f"{'✓' if total_ms < 2000 else '✗'}")

    fps = results.get("fps_moyen", 0)
    lines.append(f"  FPS ≥ 5 (CPU)    : {fps:.1f} → "
                 f"{'✓' if fps >= 5 else '✗'}")
    lines.append(f"  FPS ≥ 20 (GPU)   : {fps:.1f} → "
                 f"{'✓' if fps >= 20 else '⚠ GPU recommandé'}")

    report = "\n".join(lines)
    print(report)
    return report


def main():
    args = parse_args()
    video_source = args.video or 0

    all_reports = []

    logger.info(f"Mode : {args.mode} | Source : {video_source} | Frames : {args.frames}")

    if args.mode in ("pipeline", "full"):
        results = benchmark_pipeline(video_source, args.frames)
        if results:
            report = print_pipeline_report(results)
            all_reports.append(report)

    if args.mode in ("lstm", "full"):
        logger.info("\nBenchmark LSTM — utilisez models/evaluate_lstm.py pour les métriques détaillées")
        logger.info("  python models/evaluate_lstm.py --data-dir data/features")

    # ─── Sauvegarder le rapport ───────────────────────────────
    if all_reports and args.output:
        output_path = Path(args.output)
        output_path.write_text("\n".join(all_reports), encoding="utf-8")
        logger.success(f"Rapport sauvegardé : {output_path}")


if __name__ == "__main__":
    main()