# ──────────────────────────────────────────────────────────────────────────────
# scripts/prepare_dataset.py
#
# Prépare les datasets pour l'entraînement LSTM.
# Utilise YOLOv8 pour extraire les features (compatible Python 3.13).
# MediaPipe remplacé car mp.solutions supprimé en 0.10.30+.
#
# Features extraites par frame (105 valeurs) :
#   - Position normalisée des personnes (bbox center x, y, w, h)
#   - Vélocité des personnes (déplacement entre frames)
#   - Nombre de personnes
#   - Distance inter-personnes
#   - Ratio bbox (indicateur chute)
#   - Densité de la scène
#
# Usage :
#   python scripts/prepare_dataset.py --dataset ucf-crime --input C:\data\raw --output C:\data\features
# ──────────────────────────────────────────────────────────────────────────────

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from loguru import logger


# ─── Mapping UCF-Crime → classes LSTM ─────────────────────────
UCF_CRIME_MAPPING = {
    "Abuse":               2,
    "Arrest":              2,
    "Assault":             2,
    "Fighting":            2,
    "Robbery":             2,
    "Shooting":            2,
    "Stealing":            2,
    "Vandalism":           2,
    "RoadAccidents":       4,
    "Explosion":           4,
    "Burglary":            1,
    "Shoplifting":         1,
    "Normal_Videos":       0,
    "Normal_Videos_Anomaly": 0,
}

CLASS_NAMES = {0: "normal", 1: "loitering", 2: "violence", 3: "fall", 4: "panic"}

# Paramètres
SEQUENCE_LENGTH = 30
STEP_SIZE       = 15
INPUT_SIZE      = 105
MAX_PERSONS     = 5   # Maximum de personnes trackées par frame


def parse_args():
    parser = argparse.ArgumentParser(description="Préparation des datasets avec YOLOv8")
    parser.add_argument("--dataset",    choices=["ucf-crime", "cuhk", "both"], default="both")
    parser.add_argument("--input",      type=str, default=None)
    parser.add_argument("--output",     type=str, default="data/features")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--conf",       type=float, default=0.3, help="Seuil confiance YOLOv8")
    return parser.parse_args()


def extract_features_from_video(
    video_path: str,
    seq_len: int,
    conf_threshold: float = 0.3,
) -> list[np.ndarray]:
    """
    Extrait les features d'une vidéo avec YOLOv8.
    Compatible Python 3.13 — ne nécessite pas MediaPipe.

    Features par frame (105 valeurs) :
      - 5 personnes × 8 features = 40 (bbox, vélocité, ratio)
      - Features globales = 10 (nb personnes, distances, densité...)
      - Padding à 105 avec zéros
    """
    try:
        import cv2
        from ultralytics import YOLO

        # Charger YOLOv8 nano (rapide pour le batch)
        model = YOLO("yolov8n.pt")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.warning(f"Impossible d'ouvrir : {video_path}")
            return []

        all_frame_features = []

        # Positions précédentes pour calculer la vélocité
        prev_centers = {}   # {person_idx: (cx, cy)}

        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Réduire la résolution pour accélérer
            frame = cv2.resize(frame, (320, 240))
            h, w  = frame.shape[:2]

            # ── Détection YOLOv8 ──────────────────────────────
            results = model(
                frame,
                conf=conf_threshold,
                classes=[0],   # Uniquement les personnes
                verbose=False,
            )[0]

            persons = []
            for box in results.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                conf = float(box.conf[0])

                # Normaliser les coordonnées
                cx = (x1 + x2) / 2 / w
                cy = (y1 + y2) / 2 / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                persons.append({
                    "cx": cx, "cy": cy,
                    "bw": bw, "bh": bh,
                    "conf": conf,
                    "ratio": bw / bh if bh > 0 else 0,  # ratio > 1 = chute
                })

            # Limiter à MAX_PERSONS
            persons = persons[:MAX_PERSONS]

            # ── Features par personne ─────────────────────────
            person_features = []
            for i, p in enumerate(persons):
                # Vélocité
                prev = prev_centers.get(i, (p["cx"], p["cy"]))
                vx = (p["cx"] - prev[0]) * 10
                vy = (p["cy"] - prev[1]) * 10
                prev_centers[i] = (p["cx"], p["cy"])

                person_features.extend([
                    p["cx"], p["cy"],    # Position centre
                    p["bw"], p["bh"],    # Taille bbox
                    p["ratio"],          # Ratio (chute)
                    p["conf"],           # Confiance
                    vx, vy,              # Vélocité
                ])

            # Padding si moins de MAX_PERSONS personnes
            while len(person_features) < MAX_PERSONS * 8:
                person_features.extend([0.0] * 8)

            # ── Features globales de la scène ─────────────────
            n_persons = len(persons)

            # Distance moyenne inter-personnes
            avg_dist = 0.0
            if n_persons >= 2:
                dists = []
                for i in range(n_persons):
                    for j in range(i + 1, n_persons):
                        dx = persons[i]["cx"] - persons[j]["cx"]
                        dy = persons[i]["cy"] - persons[j]["cy"]
                        dists.append((dx**2 + dy**2) ** 0.5)
                avg_dist = sum(dists) / len(dists) if dists else 0.0

            # Distance min (personnes très proches = bagarre possible)
            min_dist = 0.0
            if n_persons >= 2:
                min_dist = min(
                    ((persons[i]["cx"] - persons[j]["cx"])**2 +
                     (persons[i]["cy"] - persons[j]["cy"])**2) ** 0.5
                    for i in range(n_persons)
                    for j in range(i + 1, n_persons)
                )

            # Vélocité moyenne de la scène
            avg_velocity = 0.0
            if person_features:
                velocities = [
                    abs(person_features[i * 8 + 6]) + abs(person_features[i * 8 + 7])
                    for i in range(min(n_persons, MAX_PERSONS))
                ]
                avg_velocity = sum(velocities) / len(velocities) if velocities else 0.0

            # Densité (personnes par unité de surface)
            density = n_persons / 10.0

            # Ratio bbox moyen (indicateur chute)
            avg_ratio = sum(p["ratio"] for p in persons) / n_persons if n_persons > 0 else 0.0

            global_features = [
                n_persons / 10.0,   # Nombre normalisé
                avg_dist,           # Distance moyenne
                min_dist,           # Distance minimum
                avg_velocity,       # Vélocité moyenne
                density,            # Densité
                avg_ratio,          # Ratio moyen (chute)
                float(n_persons >= 4),   # Attroupement
                float(min_dist < 0.15 and n_persons >= 2),  # Bagarre possible
                float(avg_velocity > 0.05),  # Mouvement rapide
                float(frame_idx) / 1000.0,  # Position temporelle normalisée
            ]

            # ── Vecteur final ─────────────────────────────────
            frame_features = person_features[:MAX_PERSONS * 8] + global_features

            # Padding à INPUT_SIZE
            while len(frame_features) < INPUT_SIZE:
                frame_features.append(0.0)

            all_frame_features.append(frame_features[:INPUT_SIZE])
            frame_idx += 1

        cap.release()

        # ── Découper en séquences glissantes ──────────────────
        sequences = []
        for i in range(0, len(all_frame_features) - seq_len + 1, STEP_SIZE):
            seq = np.array(all_frame_features[i:i + seq_len], dtype=np.float32)
            sequences.append(seq)

        logger.debug(f"{Path(video_path).name} : {len(sequences)} séquences")
        return sequences

    except Exception as e:
        logger.warning(f"Erreur extraction {Path(video_path).name} : {e}")
        return []


def prepare_dataset(
    source_dir: str,
    output_dir: str,
    label_mapping: dict,
    max_videos: int = None,
    conf_threshold: float = 0.3,
) -> dict:
    """
    Parcourt le dossier source, extrait les features et les sauvegarde.
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)

    if not source_path.exists():
        logger.error(f"Dossier source introuvable : {source_dir}")
        return {}

    stats = {}

    for folder_name, class_id in label_mapping.items():
        folder_path = source_path / folder_name
        if not folder_path.exists():
            logger.warning(f"Dossier manquant : {folder_path}")
            continue

        class_name   = CLASS_NAMES[class_id]
        class_output = output_path / class_name
        class_output.mkdir(parents=True, exist_ok=True)

        # Trouver toutes les vidéos
        video_files = (
            list(folder_path.rglob("*.mp4")) +
            list(folder_path.rglob("*.avi")) +
            list(folder_path.rglob("*.mkv")) +
            list(folder_path.rglob("*.webm")) +
            list(folder_path.rglob("*.mov"))
        )

        if max_videos:
            video_files = video_files[:max_videos]

        if not video_files:
            logger.warning(f"Aucune vidéo dans {folder_path}")
            continue

        logger.info(
            f"Traitement : {folder_name} → classe '{class_name}' "
            f"({len(video_files)} vidéos)"
        )

        total_sequences = 0

        for i, video_path in enumerate(video_files):
            sequences = extract_features_from_video(
                str(video_path), SEQUENCE_LENGTH, conf_threshold
            )

            for j, seq in enumerate(sequences):
                npy_name = f"{video_path.stem}_seq{j:04d}.npy"
                npy_path = class_output / npy_name
                np.save(str(npy_path), seq)
                total_sequences += 1

            if (i + 1) % 5 == 0 or (i + 1) == len(video_files):
                logger.info(
                    f"  {i+1}/{len(video_files)} vidéos "
                    f"— {total_sequences} séquences"
                )

        stats[class_name] = total_sequences
        logger.success(
            f"Classe '{class_name}' : {total_sequences} séquences extraites"
        )

    return stats


def main():
    args = parse_args()

    logger.info("Démarrage de la préparation du dataset (YOLOv8)")
    logger.info(f"Sortie : {args.output}")

    total_stats = {}

    if args.dataset in ("ucf-crime", "both"):
        source = args.input or "data/raw/UCF-Crime"
        logger.info(f"\n── UCF-Crime Dataset ── Source : {source}")
        stats = prepare_dataset(
            source_dir=source,
            output_dir=args.output,
            label_mapping=UCF_CRIME_MAPPING,
            max_videos=args.max_videos,
            conf_threshold=args.conf,
        )
        total_stats.update(stats)

    # ── Résumé ────────────────────────────────────────────────
    logger.info("\n" + "=" * 50)
    logger.info("RÉSUMÉ DE LA PRÉPARATION")
    logger.info("=" * 50)

    total = 0
    for class_name, count in total_stats.items():
        logger.info(f"  {class_name:<15} : {count:>6} séquences")
        total += count

    logger.info(f"  {'TOTAL':<15} : {total:>6} séquences")
    logger.info(f"\nFeatures sauvegardées dans : {args.output}")
    logger.info("Prêt pour l'entraînement : python models/train_lstm.py")


if __name__ == "__main__":
    main()