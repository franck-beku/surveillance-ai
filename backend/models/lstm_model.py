# ──────────────────────────────────────────────────────────────────────────────
# models/lstm_model.py
#
# Architecture PyTorch du modèle LSTM pour la classification comportementale.
#
# Architecture :
#   Entrée  : (batch, sequence_length=30, input_size=105)
#   LSTM    : 2 couches, hidden_size=128, dropout=0.3
#   Sortie  : (batch, num_classes=5) via couche fully-connected
#
# Classes de sortie :
#   0 = Normal     1 = Errance    2 = Violence    3 = Chute    4 = Panique
#
# Entraînement : voir scripts/train_lstm.py
# ──────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn


class BehaviorLSTMModel(nn.Module):
    """
    Réseau LSTM pour la classification de comportements suspects.

    Prend en entrée une séquence temporelle de vecteurs de features
    extraits par MediaPipe (keypoints + features géométriques).

    Args:
        input_size  : nombre de features par frame (défaut 105)
        hidden_size : taille de la couche cachée LSTM (défaut 128)
        num_layers  : nombre de couches LSTM empilées (défaut 2)
        num_classes : nombre de classes de sortie (défaut 5)
        dropout     : taux de dropout entre les couches (défaut 0.3)
    """

    def __init__(
        self,
        input_size: int  = 105,
        hidden_size: int = 128,
        num_layers: int  = 2,
        num_classes: int = 5,
        dropout: float   = 0.3,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # ── Normalisation de l'entrée ──────────────────────────────
        # BatchNorm1d sur les features pour stabiliser l'entraînement
        # et rendre le modèle robuste aux variations d'éclairage/résolution
        self.input_norm = nn.BatchNorm1d(input_size)

        # ── Couches LSTM ───────────────────────────────────────────
        # batch_first=True : format (batch, sequence, features)
        # dropout appliqué entre les couches (pas sur la dernière)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,    # Unidirectionnel pour l'inférence temps réel
        )

        # ── Régularisation ─────────────────────────────────────────
        self.dropout = nn.Dropout(dropout)

        # ── Couche de classification ───────────────────────────────
        # Prend la dernière sortie LSTM (état final de la séquence)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Passage avant du réseau.

        Args:
            x : tenseur d'entrée (batch_size, sequence_length, input_size)

        Returns:
            logits : (batch_size, num_classes) — sans softmax
                     Appliquer softmax pour obtenir des probabilités
        """
        batch_size, seq_len, features = x.shape

        # ── Normalisation frame par frame ──────────────────────────
        # Reshape pour BatchNorm1d : (batch * seq, features)
        x_reshaped = x.view(batch_size * seq_len, features)
        x_normed   = self.input_norm(x_reshaped)
        x          = x_normed.view(batch_size, seq_len, features)

        # ── Passage dans le LSTM ───────────────────────────────────
        # lstm_out : (batch, seq, hidden) — sorties à chaque timestep
        # (h_n, c_n) : états cachés finaux
        lstm_out, (h_n, c_n) = self.lstm(x)

        # On utilise uniquement la sortie du dernier timestep
        # qui encode l'information de toute la séquence
        last_output = lstm_out[:, -1, :]    # (batch, hidden_size)

        # ── Dropout + classification ───────────────────────────────
        out = self.dropout(last_output)
        logits = self.classifier(out)       # (batch, num_classes)

        return logits

    def predict(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Prédit la classe et la confiance pour une séquence.

        Args:
            x : (1, sequence_length, input_size) — une seule séquence

        Returns:
            (predicted_class, confidence) — scalaires
        """
        with torch.no_grad():
            logits = self.forward(x)
            probs  = torch.softmax(logits, dim=1)
            confidence, predicted_class = probs.max(dim=1)
        return predicted_class, confidence