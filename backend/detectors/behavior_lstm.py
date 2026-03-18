# ──────────────────────────────────────────────────────────────────────────────
# detectors/behavior_lstm.py
#
# Classification comportementale avec un réseau LSTM (PyTorch).
# Détecte : errance (UC3), violence/bagarre (UC7), panique (UC9).
#
# Architecture (définie dans models/lstm_model.py) :
#   - Entrée : séquence de 30 frames × 105 features
#   - 2 couches LSTM, hidden size 128, dropout 0.3
#   - Sortie : softmax sur 5 classes
#
# Classes de sortie :
#   0 = Normal     → aucune alerte
#   1 = Errance    → UC3
#   2 = Violence   → UC7
#   3 = Chute      → UC2 (confirmation supplémentaire)
#   4 = Panique    → UC9
#
# Le LSTM reçoit les features extraites par PoseAnalyzer.
# ──────────────────────────────────────────────────────────────────────────────

from collections import deque
from dataclasses import dataclass
from typing import Optional
import numpy as np
from loguru import logger

from detectors.pose_analyzer import PoseResult
from config.settings import settings, thresholds


# ─── Classes de comportement ──────────────────────────────────

class BehaviorClass:
    NORMAL    = 0
    LOITERING = 1   # UC3 — errance
    VIOLENCE  = 2   # UC7 — bagarre
    FALL      = 3   # UC2 — chute (confirmation LSTM)
    PANIC     = 4   # UC9 — panique

    NAMES = {
        0: "normal",
        1: "loitering",
        2: "violence",
        3: "fall",
        4: "panic",
    }


@dataclass
class BehaviorPrediction:
    """Résultat de classification comportementale pour une personne."""
    track_id: int
    behavior_class: int         # Index de la classe (0-4)
    behavior_name: str          # Nom lisible
    confidence: float           # Score de confiance softmax [0.0 - 1.0]
    is_anomaly: bool            # True si comportement anormal détecté


class BehaviorLSTM:
    """
    Classifieur comportemental basé sur LSTM.

    Pour chaque personne trackée, maintient une fenêtre glissante
    de 30 frames de features. À chaque frame, si la fenêtre est
    complète, lance une inférence LSTM.

    Cycle de vie :
        lstm = BehaviorLSTM()
        lstm.load()                          # Charger les poids PyTorch
        predictions = lstm.update(poses)     # Analyser chaque frame
        lstm.unload()
    """

    # Paramètres du modèle (doivent correspondre au modèle entraîné)
    SEQUENCE_LENGTH = 30     # Frames par séquence
    INPUT_SIZE      = 105    # Features par frame
    NUM_CLASSES     = 5

    def __init__(self):
        self._model   = None
        self._loaded  = False
        self._device  = None

        # Buffer de séquences par personne : track_id → deque(maxlen=30)
        self._sequences: dict[int, deque] = {}

        # Seuil de confiance depuis thresholds.yaml
        self._confidence_threshold = thresholds.get(
            "lstm", "confidence_threshold", 0.70
        )
        self._weights_path = thresholds.get(
            "lstm", "weights_path", "models/weights/lstm_behavior.pth"
        )

    def load(self) -> None:
        """
        Charge les poids du modèle LSTM entraîné.
        Si les poids n'existent pas, le détecteur fonctionne en mode
        "pas de prédiction" sans planter le système.
        """
        try:
            import torch
            from models.lstm_model import BehaviorLSTMModel

            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"LSTM : utilisation de {self._device}")

            # Instancier l'architecture
            self._model = BehaviorLSTMModel(
                input_size=self.INPUT_SIZE,
                hidden_size=thresholds.get("lstm", "hidden_size", 128),
                num_layers=thresholds.get("lstm", "num_layers", 2),
                num_classes=self.NUM_CLASSES,
                dropout=thresholds.get("lstm", "dropout", 0.3),
            ).to(self._device)

            # Charger les poids si le fichier existe
            import os
            weights_full_path = os.path.join(
                settings.MODELS_DIR, "lstm_behavior.pth"
            )
            if os.path.exists(weights_full_path):
                state_dict = torch.load(
                    weights_full_path,
                    map_location=self._device,
                    weights_only=True,
                )
                self._model.load_state_dict(state_dict)
                self._model.eval()
                logger.success(f"Poids LSTM chargés depuis {weights_full_path}")
            else:
                # Mode sans poids — le modèle retourne des prédictions aléatoires
                # Utile pour le développement sans modèle entraîné
                self._model.eval()
                logger.warning(
                    f"Poids LSTM introuvables ({weights_full_path}). "
                    "Le détecteur comportemental est désactivé."
                )

            self._loaded = True

        except ImportError:
            logger.error("PyTorch non installé — pip install torch")
        except Exception as e:
            logger.error(f"Erreur chargement LSTM : {e}")

    def update(self, pose_results: list[PoseResult]) -> list[BehaviorPrediction]:
        """
        Met à jour les buffers de séquences et lance les inférences LSTM.

        Args:
            pose_results : analyses de posture de la frame courante

        Returns:
            Liste des prédictions pour les personnes ayant une séquence complète
        """
        if not self._loaded or self._model is None:
            return []

        predictions = []

        for pose in pose_results:
            # ── Récupérer ou créer le buffer de séquence ──────────
            if pose.track_id not in self._sequences:
                self._sequences[pose.track_id] = deque(maxlen=self.SEQUENCE_LENGTH)

            buffer = self._sequences[pose.track_id]

            # ── Ajouter les features de cette frame ───────────────
            features = pose.to_feature_vector()
            buffer.append(features)

            # ── Inférence uniquement si séquence complète ─────────
            if len(buffer) < self.SEQUENCE_LENGTH:
                continue  # Pas encore assez de frames

            prediction = self._infer(pose.track_id, buffer)
            if prediction:
                predictions.append(prediction)

        # Nettoyer les buffers des personnes ayant quitté la scène
        active_ids = {p.track_id for p in pose_results}
        self._sequences = {k: v for k, v in self._sequences.items() if k in active_ids}

        return predictions

    def _infer(
        self, track_id: int, buffer: deque
    ) -> Optional[BehaviorPrediction]:
        """
        Lance une inférence LSTM sur la séquence de 30 frames.

        Args:
            track_id : ID DeepSORT de la personne
            buffer   : séquence de 30 vecteurs de features

        Returns:
            BehaviorPrediction ou None si confiance insuffisante
        """
        try:
            import torch

            # Convertir le buffer en tenseur (1, 30, 105)
            sequence = np.array(list(buffer), dtype=np.float32)
            tensor   = torch.tensor(sequence).unsqueeze(0).to(self._device)

            with torch.no_grad():
                output = self._model(tensor)                    # (1, num_classes)
                probs  = torch.softmax(output, dim=1)           # Probabilités
                confidence, predicted_class = probs.max(dim=1)

            conf  = confidence.item()
            cls   = predicted_class.item()
            name  = BehaviorClass.NAMES.get(cls, "unknown")

            # Ignorer les prédictions "Normal" et les faibles confiances
            if cls == BehaviorClass.NORMAL or conf < self._confidence_threshold:
                return None

            logger.debug(
                f"LSTM : personne #{track_id} → {name} "
                f"(confiance {conf:.2f})"
            )

            return BehaviorPrediction(
                track_id=track_id,
                behavior_class=cls,
                behavior_name=name,
                confidence=conf,
                is_anomaly=True,
            )

        except Exception as e:
            logger.error(f"Erreur inférence LSTM : {e}")
            return None

    def unload(self) -> None:
        """Libère la mémoire GPU."""
        self._model    = None
        self._loaded   = False
        self._sequences.clear()
        logger.info("BehaviorLSTM déchargé")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def buffer_sizes(self) -> dict[int, int]:
        """Retourne la taille des buffers actifs (utile pour le débogage)."""
        return {k: len(v) for k, v in self._sequences.items()}