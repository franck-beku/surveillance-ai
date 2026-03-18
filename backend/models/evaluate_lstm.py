# ──────────────────────────────────────────────────────────────────────────────
# models/evaluate_lstm.py
#
# Script de benchmark et validation du modèle LSTM entraîné.
# Calcule précision, rappel, F1-score par classe et matrice de confusion.
#
# Utilisation :
#   python models/evaluate_lstm.py
#   python models/evaluate_lstm.py --weights models/weights/lstm_behavior.pth
#   python models/evaluate_lstm.py --data-dir data/features --threshold 0.7
#
# Métriques cibles (selon documentation) :
#   - Précision globale : ≥ 80%
#   - Rappel global     : ≥ 75%
#   - F1-score global   : ≥ 0.77
#   - Latence           : < 2 secondes par inférence
# ──────────────────────────────────────────────────────────────────────────────

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from loguru import logger

from config.settings import settings


CLASS_NAMES = {
    0: "Normal",
    1: "Errance (UC3)",
    2: "Violence (UC7)",
    3: "Chute (UC2)",
    4: "Panique (UC9)",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Évaluation du modèle LSTM")
    parser.add_argument("--weights",   type=str,   default=None,  help="Chemin vers les poids .pth")
    parser.add_argument("--data-dir",  type=str,   default="data/features", help="Dossier features")
    parser.add_argument("--threshold", type=float, default=0.70,  help="Seuil de confiance")
    parser.add_argument("--seq-len",   type=int,   default=30,    help="Longueur de séquence")
    return parser.parse_args()


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calcule précision, rappel et F1-score par classe et globalement.
    Implémentation manuelle sans sklearn pour éviter la dépendance.
    """
    n_classes = len(CLASS_NAMES)
    metrics   = {}

    all_precision = []
    all_recall    = []
    all_f1        = []

    for cls in range(n_classes):
        # Vrais positifs, faux positifs, faux négatifs
        tp = ((y_pred == cls) & (y_true == cls)).sum()
        fp = ((y_pred == cls) & (y_true != cls)).sum()
        fn = ((y_pred != cls) & (y_true == cls)).sum()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)

        metrics[CLASS_NAMES[cls]] = {
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
            "support":   int((y_true == cls).sum()),
        }
        all_precision.append(precision)
        all_recall.append(recall)
        all_f1.append(f1)

    # Moyennes macro (non pondérées)
    metrics["GLOBAL (macro)"] = {
        "precision": round(np.mean(all_precision), 4),
        "recall":    round(np.mean(all_recall), 4),
        "f1":        round(np.mean(all_f1), 4),
        "support":   len(y_true),
    }

    return metrics


def print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Affiche la matrice de confusion dans le terminal."""
    n = len(CLASS_NAMES)
    matrix = np.zeros((n, n), dtype=int)

    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1

    # En-tête
    header = "Réel \\ Prédit".ljust(20)
    for cls_id in range(n):
        name = CLASS_NAMES[cls_id].split(" ")[0][:8]  # Nom court
        header += f"{name:>10}"
    print("\n" + header)
    print("-" * (20 + n * 10))

    # Lignes
    for i in range(n):
        row = CLASS_NAMES[i][:18].ljust(20)
        for j in range(n):
            # Mettre en évidence la diagonale (vrais positifs)
            val = matrix[i][j]
            row += f"{val:>10}"
        print(row)
    print()


def benchmark_latency(model, device, seq_len: int, n_runs: int = 100) -> float:
    """
    Mesure la latence d'inférence moyenne sur N exécutions.
    Retourne la latence en millisecondes.
    """
    import torch
    dummy_input = torch.randn(1, seq_len, 105).to(device)

    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            model(dummy_input)

    # Mesure
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            model(dummy_input)
    elapsed = (time.perf_counter() - start) / n_runs * 1000  # ms

    return elapsed


def evaluate(args) -> None:
    """Évalue le modèle chargé sur le dataset de test."""
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from models.lstm_model import BehaviorLSTMModel
        from models.train_lstm import load_dataset
    except ImportError as e:
        logger.error(f"Dépendance manquante : {e}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Évaluation sur : {device}")

    # ── Charger les poids ─────────────────────────────────────
    weights_path = args.weights or os.path.join(settings.MODELS_DIR, "lstm_behavior.pth")

    if not os.path.exists(weights_path):
        logger.error(
            f"Poids introuvables : {weights_path}\n"
            "Lancez d'abord : python models/train_lstm.py"
        )
        return

    model = BehaviorLSTMModel(
        input_size=105, hidden_size=128, num_layers=2,
        num_classes=len(CLASS_NAMES), dropout=0.0,  # Pas de dropout en éval
    ).to(device)

    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    logger.success(f"Poids chargés : {weights_path}")

    # ── Charger les données ───────────────────────────────────
    X, y = load_dataset(args.data_dir, args.seq_len)
    dataset = TensorDataset(torch.tensor(X), torch.tensor(y))
    loader  = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    # ── Inférence sur tout le dataset ─────────────────────────
    all_preds  = []
    all_labels = []
    all_confs  = []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            probs   = torch.softmax(outputs, dim=1)
            confs, preds = probs.max(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.numpy())
            all_confs.extend(confs.cpu().numpy())

    y_pred = np.array(all_preds)
    y_true = np.array(all_labels)
    confs  = np.array(all_confs)

    # Appliquer le seuil de confiance
    # Les prédictions sous le seuil sont reclassées en "Normal" (0)
    y_pred_filtered = np.where(confs >= args.threshold, y_pred, 0)

    # ── Afficher les résultats ─────────────────────────────────
    print("\n" + "="*60)
    print(f"  RAPPORT D'ÉVALUATION — Seuil confiance : {args.threshold:.0%}")
    print("="*60)

    metrics = compute_metrics(y_true, y_pred_filtered)

    # Tableau des métriques par classe
    print(f"\n{'Classe':<22} {'Précision':>10} {'Rappel':>10} {'F1':>10} {'Support':>10}")
    print("-" * 62)

    for class_name, m in metrics.items():
        sep = "─" * 62 if "GLOBAL" in class_name else ""
        if sep:
            print(sep)
        print(
            f"{class_name:<22} "
            f"{m['precision']:>10.2%} "
            f"{m['recall']:>10.2%} "
            f"{m['f1']:>10.4f} "
            f"{m['support']:>10}"
        )

    # ── Matrice de confusion ───────────────────────────────────
    print("\nMatrice de confusion :")
    print_confusion_matrix(y_true, y_pred_filtered)

    # ── Benchmark latence ──────────────────────────────────────
    latency_ms = benchmark_latency(model, device, args.seq_len)
    print(f"Latence d'inférence moyenne : {latency_ms:.2f} ms")
    print(f"Objectif : < 2000 ms → {'✓ OK' if latency_ms < 2000 else '✗ TROP LENT'}")

    # ── Vérification des objectifs ─────────────────────────────
    global_m = metrics["GLOBAL (macro)"]
    print("\nVérification des objectifs documentés :")
    print(f"  Précision ≥ 80% : {global_m['precision']:.2%} → "
          f"{'✓' if global_m['precision'] >= 0.80 else '✗'}")
    print(f"  Rappel ≥ 75%    : {global_m['recall']:.2%} → "
          f"{'✓' if global_m['recall'] >= 0.75 else '✗'}")
    print(f"  F1 ≥ 0.77       : {global_m['f1']:.4f} → "
          f"{'✓' if global_m['f1'] >= 0.77 else '✗'}")
    print()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)