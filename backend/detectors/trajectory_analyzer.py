# ──────────────────────────────────────────────────────────────────────────────
# detectors/trajectory_analyzer.py
#
# Détection de filature / harcèlement (UC10).
#
# Algorithme basé sur la corrélation de Pearson des trajectoires.
# Source : DeepSORT tracking + analyse mathématique des trajectoires
#
# Une filature est confirmée si :
#   1. Distance constante entre suiveur et suivi (1-3 mètres en scène réelle)
#   2. Corrélation de Pearson entre les deux trajectoires ≥ 0.80
#   3. Durée de suivi ≥ 30-60 secondes (configurable)
#
# La corrélation de Pearson mesure si deux séries de positions évoluent
# de la même façon dans le temps. Si personne A suit personne B, leurs
# coordonnées Y et X seront fortement corrélées.
# ──────────────────────────────────────────────────────────────────────────────

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from detectors.yolo_detector import TrackedPerson
from config.settings import thresholds


@dataclass
class TrajectoryBuffer:
    """
    Historique des positions d'une personne sur une fenêtre temporelle.
    Utilisé pour calculer la corrélation avec d'autres personnes.
    """
    track_id: int
    positions: deque = field(default_factory=lambda: deque(maxlen=60))

    def add(self, cx: float, cy: float) -> None:
        """Ajoute une position normalisée [0.0 - 1.0]."""
        self.positions.append((cx, cy))

    @property
    def xs(self) -> list[float]:
        return [p[0] for p in self.positions]

    @property
    def ys(self) -> list[float]:
        return [p[1] for p in self.positions]

    def is_full(self, min_length: int) -> bool:
        return len(self.positions) >= min_length


@dataclass
class FollowingState:
    """État de suivi entre deux personnes (suiveur, suivi)."""
    follower_id: int
    target_id: int
    follow_frames: int = 0     # Frames de suivi confirmé
    correlation: float = 0.0   # Dernière corrélation calculée
    alert_sent: bool = False


class TrajectoryAnalyzer:
    """
    Détecte les comportements de filature en analysant la similarité
    des trajectoires entre paires de personnes.

    Pour chaque paire (A, B), calcule :
      1. La distance moyenne A→B sur la fenêtre temporelle
      2. La corrélation de Pearson entre les trajectoires
      3. La durée de suivi si les deux critères sont validés
    """

    def __init__(self):
        # Buffers de trajectoires par personne
        self._trajectories: dict[int, TrajectoryBuffer] = {}
        # États de suivi par paire (follower_id, target_id)
        self._follow_states: dict[tuple[int, int], FollowingState] = {}

        # Seuils depuis thresholds.yaml
        cfg = thresholds.following
        self._min_distance          = cfg.get("min_distance", 0.08)
        self._max_distance          = cfg.get("max_distance", 0.30)
        self._correlation_threshold = cfg.get("correlation_threshold", 0.80)
        self._min_follow_frames     = int(
            cfg.get("min_duration_seconds", 30) * 10  # Assume 10 FPS
        )
        self._trajectory_window     = cfg.get("trajectory_window", 60)

    def update(
        self,
        persons: list[TrackedPerson],
        frame_w: int,
        frame_h: int,
    ) -> list[tuple[int, int]]:
        """
        Met à jour les trajectoires et détecte les filatures.

        Args:
            persons : personnes trackées cette frame
            frame_w, frame_h : dimensions de la frame

        Returns:
            Liste de tuples (follower_id, target_id) pour les filatures détectées
        """
        if len(persons) < 2:
            return []

        # ── Mettre à jour les buffers de trajectoires ─────────────
        for person in persons:
            cx = person.bbox.center_x / frame_w
            cy = person.bbox.center_y / frame_h

            if person.track_id not in self._trajectories:
                self._trajectories[person.track_id] = TrajectoryBuffer(
                    track_id=person.track_id,
                    positions=deque(maxlen=self._trajectory_window)
                )
            self._trajectories[person.track_id].add(cx, cy)

        # ── Analyser les paires ───────────────────────────────────
        following_pairs = []
        person_ids = [p.track_id for p in persons]

        for i, id_a in enumerate(person_ids):
            for id_b in person_ids[i + 1:]:
                traj_a = self._trajectories.get(id_a)
                traj_b = self._trajectories.get(id_b)

                if not traj_a or not traj_b:
                    continue
                # Attendre que les deux aient assez d'historique
                if not traj_a.is_full(20) or not traj_b.is_full(20):
                    continue

                # ── Vérifier la distance ──────────────────────────
                dist = self._compute_average_distance(traj_a, traj_b)
                if not (self._min_distance <= dist <= self._max_distance):
                    continue

                # ── Calculer la corrélation de Pearson ────────────
                corr = self._pearson_correlation(traj_a, traj_b)
                if corr < self._correlation_threshold:
                    continue

                # ── Déterminer qui suit qui ────────────────────────
                # Le "suiveur" est celui qui se déplace vers l'autre
                follower_id, target_id = self._determine_follower(id_a, id_b)

                # ── Mettre à jour l'état de suivi ─────────────────
                key = (follower_id, target_id)
                state = self._follow_states.setdefault(
                    key, FollowingState(follower_id=follower_id, target_id=target_id)
                )
                state.follow_frames += 1
                state.correlation    = corr

                if (state.follow_frames >= self._min_follow_frames
                        and not state.alert_sent):
                    state.alert_sent = True
                    following_pairs.append((follower_id, target_id))
                    logger.warning(
                        f"Filature détectée : personne #{follower_id} "
                        f"suit personne #{target_id} "
                        f"(corrélation={corr:.2f}, "
                        f"durée={state.follow_frames/10:.0f}s)"
                    )

        # Nettoyer les états des personnes ayant quitté la scène
        active_ids = set(person_ids)
        self._trajectories = {k: v for k, v in self._trajectories.items() if k in active_ids}
        self._follow_states = {
            k: v for k, v in self._follow_states.items()
            if k[0] in active_ids and k[1] in active_ids
        }

        return following_pairs

    def _compute_average_distance(
        self,
        traj_a: TrajectoryBuffer,
        traj_b: TrajectoryBuffer,
    ) -> float:
        """
        Calcule la distance moyenne entre deux trajectoires sur leur
        fenêtre commune de positions.
        """
        # Utiliser les N dernières positions communes
        n = min(len(traj_a.positions), len(traj_b.positions), 20)
        if n == 0:
            return float("inf")

        pos_a = list(traj_a.positions)[-n:]
        pos_b = list(traj_b.positions)[-n:]

        distances = [
            math.hypot(a[0] - b[0], a[1] - b[1])
            for a, b in zip(pos_a, pos_b)
        ]
        return sum(distances) / len(distances)

    def _pearson_correlation(
        self,
        traj_a: TrajectoryBuffer,
        traj_b: TrajectoryBuffer,
    ) -> float:
        """
        Calcule la corrélation de Pearson entre deux trajectoires.
        Une corrélation élevée (~0.8+) indique que les deux personnes
        se déplacent de façon similaire = signe de filature.

        Utilise scipy.stats pour un calcul robuste.
        Retourne la valeur absolue (on veut la similarité, pas le signe).
        """
        try:
            from scipy.stats import pearsonr

            n = min(len(traj_a.positions), len(traj_b.positions))
            if n < 10:
                return 0.0

            xa = list(traj_a.xs)[-n:]
            ya = list(traj_a.ys)[-n:]
            xb = list(traj_b.xs)[-n:]
            yb = list(traj_b.ys)[-n:]

            # Corrélation sur X et Y séparément, prendre la moyenne
            corr_x, _ = pearsonr(xa, xb)
            corr_y, _ = pearsonr(ya, yb)

            # Valeur absolue car on cherche la similarité de trajectoire
            return (abs(corr_x) + abs(corr_y)) / 2

        except Exception:
            return 0.0

    def _determine_follower(
        self, id_a: int, id_b: int
    ) -> tuple[int, int]:
        """
        Détermine lequel des deux est le suiveur.
        Heuristique : le suiveur est celui qui arrive légèrement après l'autre
        dans les changements de direction.

        Pour l'instant : retourne (id_a, id_b) par défaut.
        Une implémentation plus précise analyserait le décalage temporel
        (cross-corrélation avec lag).
        """
        # TODO : implémenter la cross-corrélation avec décalage temporel
        return id_a, id_b

    def reset(self) -> None:
        """Réinitialise tous les états."""
        self._trajectories.clear()
        self._follow_states.clear()