# ──────────────────────────────────────────────────────────────────────────────
# models/train_lstm.py
#
# Script d'entraînement du modèle LSTM comportemental.
#
# Utilisation :
#   python models/train_lstm.py
#   python models/train_lstm.py --epochs 50 --batch-size 32 --lr 0.001
#
# Datasets supportés :
#   - Fichiers .npy pré-extraits par prepare_dataset.py (YOLOv8)
#   - Données synthétiques (fallback si aucun fichier trouvé)
#
# Pipeline d'entraînement :
#   1. Charger les fichiers .npy depuis data/features/
#   2. Construire les séquences de 30 frames × 105 features
#   3. Entraîner le LSTM avec validation croisée (80/20)
#   4. Sauvegarder les meilleurs poids dans models/weights/
# ──────────────────────────────────────────────────────────────────────────────

import argparse
import os
import sys
from pathlib import Path

# Ajouter le dossier backend au path pour les imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from loguru import logger

from config.settings import settings


# ─── Labels des classes ───────────────────────────────────────
# Doit correspondre à BehaviorClass dans behavior_lstm.py
CLASS_NAMES = {
    0: "normal",
    1: "loitering",   # UC3 — errance
    2: "violence",    # UC7 — bagarre
    3: "fall",        # UC2 — chute
    4: "panic",       # UC9 — panique
}


def parse_args():
    """Arguments en ligne de commande."""
    parser = argparse.ArgumentParser(description="Entraînement LSTM comportemental")
    parser.add_argument("--epochs",      type=int,   default=30,    help="Nombre d'epochs")
    parser.add_argument("--batch-size",  type=int,   default=16,    help="Taille du batch")
    parser.add_argument("--lr",          type=float, default=0.001, help="Taux d'apprentissage")
    parser.add_argument("--seq-len",     type=int,   default=30,    help="Longueur de séquence")
    parser.add_argument("--hidden-size", type=int,   default=128,   help="Taille couche cachée")
    parser.add_argument("--data-dir",    type=str,   default="data/features", help="Dossier features .npy")
    parser.add_argument("--output",      type=str,   default=None,  help="Chemin de sortie des poids")
    return parser.parse_args()


def load_dataset(data_dir: str, seq_len: int) -> tuple:
    """
    Charge le dataset depuis les fichiers .npy pré-extraits par prepare_dataset.py.

    Structure attendue :
        C:/data/features/
            normal/     → fichiers .npy de comportements normaux
            loitering/  → fichiers .npy d'errance (UC3)
            violence/   → fichiers .npy de violence (UC7)
            fall/       → fichiers .npy de chutes (UC2)
            panic/      → fichiers .npy de panique (UC9)

    Chaque fichier .npy contient un array de shape (seq_len, 105).
    Si aucune donnée n'est trouvée, génère des données synthétiques.
    """
    data_path = Path(data_dir)

    # Vérifier que le dossier existe
    if not data_path.exists():
        logger.warning(
            f"Dossier de données introuvable : {data_dir}\n"
            "Génération de données synthétiques pour les tests.\n"
            "Lancez d'abord : python scripts/prepare_dataset.py"
        )
        return _generate_synthetic_data(seq_len)

    all_sequences = []
    all_labels    = []

    # Parcourir chaque classe
    for class_id, class_name in CLASS_NAMES.items():
        class_dir = data_path / class_name
        if not class_dir.exists():
            logger.warning(f"Dossier manquant pour classe '{class_name}'")
            continue

        # Charger directement les fichiers .npy pré-extraits
        # (générés par prepare_dataset.py avec YOLOv8)
        npy_files = list(class_dir.glob("*.npy"))
        logger.info(f"Classe '{class_name}' : {len(npy_files)} séquence(s)")

        for npy_path in npy_files:
            try:
                seq = np.load(str(npy_path))

                # Vérifier que la shape correspond à (seq_len, 105)
                if seq.shape == (seq_len, 105):
                    all_sequences.append(seq)
                    all_labels.append(class_id)
                else:
                    logger.debug(
                        f"Shape inattendue {seq.shape} pour {npy_path.name} "
                        f"(attendu ({seq_len}, 105)) — ignoré"
                    )

            except Exception as e:
                logger.warning(f"Erreur chargement {npy_path.name} : {e}")

    # Si aucune séquence chargée → fallback données synthétiques
    if not all_sequences:
        logger.error(
            "Aucune donnée chargée — vérifiez le dossier data/\n"
            "Assurez-vous d'avoir lancé : python scripts/prepare_dataset.py"
        )
        return _generate_synthetic_data(seq_len)

    X = np.array(all_sequences, dtype=np.float32)
    y = np.array(all_labels,    dtype=np.int64)

    logger.info(f"Dataset chargé : {len(X)} séquences, {len(CLASS_NAMES)} classes")
    return X, y


def _generate_synthetic_data(seq_len: int) -> tuple:
    """
    Génère des données synthétiques pour tester le pipeline d'entraînement.
    ATTENTION : ces données ne produisent pas un modèle utilisable en production.
    Remplacez par de vraies données pour un modèle performant.
    """
    logger.info("Génération de données synthétiques (100 séquences par classe)...")
    n_per_class = 100
    n_classes   = len(CLASS_NAMES)
    n_features  = 105

    X = np.random.randn(n_per_class * n_classes, seq_len, n_features).astype(np.float32)
    y = np.repeat(np.arange(n_classes), n_per_class).astype(np.int64)

    # Ajouter des patterns distincts par classe pour faciliter l'apprentissage
    for cls in range(n_classes):
        mask = y == cls
        X[mask, :, cls * 2] += cls * 0.5  # Signal distinctif par classe

    return X, y


def train(args) -> None:
    """Boucle d'entraînement principale."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset, random_split
        from models.lstm_model import BehaviorLSTMModel
    except ImportError as e:
        logger.error(f"PyTorch non installé : {e}\npip install torch")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Entraînement sur : {device}")

    # ── Charger les données ───────────────────────────────────
    # Charge les fichiers .npy depuis data_dir
    X, y = load_dataset(args.data_dir, args.seq_len)
    logger.info(f"Données : X={X.shape}, y={y.shape}")

    # Afficher la distribution des classes
    for cls_id, cls_name in CLASS_NAMES.items():
        count = (y == cls_id).sum()
        logger.info(f"  Classe {cls_id} ({cls_name}) : {count} séquences")

    # ── Créer les datasets train/validation (80/20) ───────────
    dataset    = TensorDataset(torch.tensor(X), torch.tensor(y))
    n_train    = int(len(dataset) * 0.8)
    n_val      = len(dataset) - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=args.batch_size, shuffle=False, num_workers=0)

    logger.info(f"Train : {n_train} séq | Validation : {n_val} séq")

    # ── Instancier le modèle ──────────────────────────────────
    model = BehaviorLSTMModel(
        input_size=105,
        hidden_size=args.hidden_size,
        num_layers=2,
        num_classes=len(CLASS_NAMES),
        dropout=0.3,
    ).to(device)

    # Gestion du déséquilibre de classes
    # Les classes rares ont plus de poids pour éviter que le modèle
    # ne prédict toujours "normal" (classe majoritaire)
    class_counts  = np.bincount(y, minlength=len(CLASS_NAMES)).astype(np.float32)
    class_weights = torch.tensor(1.0 / (class_counts + 1e-6)).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    # ── Boucle d'entraînement ─────────────────────────────────
    best_val_acc  = 0.0
    output_path   = args.output or os.path.join(settings.MODELS_DIR, "lstm_behavior.pth")

    for epoch in range(1, args.epochs + 1):
        # ── Phase entraînement ────────────────────────────────
        model.train()
        train_loss    = 0.0
        train_correct = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss    = criterion(outputs, y_batch)
            loss.backward()

            # Gradient clipping pour stabiliser l'entraînement LSTM
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss    += loss.item()
            train_correct += (outputs.argmax(1) == y_batch).sum().item()

        train_acc  = train_correct / n_train
        train_loss /= len(train_loader)

        # ── Phase validation ──────────────────────────────────
        model.eval()
        val_correct = 0

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                outputs = model(X_batch)
                val_correct += (outputs.argmax(1) == y_batch).sum().item()

        val_acc = val_correct / n_val
        scheduler.step(1.0 - val_acc)

        logger.info(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Train acc: {train_acc:.2%} | "
            f"Val acc: {val_acc:.2%}"
        )

        # Sauvegarder les meilleurs poids
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), output_path)
            logger.success(
                f"Meilleurs poids sauvegardés → {output_path} "
                f"(val_acc={val_acc:.2%})"
            )

    logger.success(
        f"Entraînement terminé.\n"
        f"Meilleure précision validation : {best_val_acc:.2%}\n"
        f"Poids sauvegardés : {output_path}"
    )


if __name__ == "__main__":
    args = parse_args()
    train(args)