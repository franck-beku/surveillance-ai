# ──────────────────────────────────────────────────────────────────────────────
# detectors/crowd_analyzer.py
#
# Analyse de comportements de foule : attroupement (UC4) et panique (UC9).
#
# UC4 — Attroupement suspect :
#   Détecte un regroupement soudain de N personnes proches les unes des autres.
#   Indicateurs : densité, agitation, mouvements rapides.
#
# UC9 — Mouvement de panique :
#   Détecte un déplacement rapide et coordonné de la foule dans une direction.
#   Indicateurs : vitesse élevée, consensus de direction (>70%), accélération.
#   Source : UMN dataset — optical flow global + vélocité DeepSORT
# ──────────────────────────────────────────────────────────────────────────────

import math
from collections import deque
from dataclasses import dataclass, field
from loguru import logger

from detectors.yolo_detector import TrackedPerson
from config.settings import thresholds


@dataclass
class PersonMotion:
    """Vecteur de mouvement d'une personne entre deux frames."""
    track_id: int
    cx: float       # Centre X normalisé actuel
    cy: float       # Centre Y normalisé actuel
    vx: float = 0.0  # Vélocité X (pixels/frame)
    vy: float = 0.0  # Vélocité Y (pixels/frame)

    @property
    def speed(self) -> float:
        """Vitesse scalaire."""
        return math.hypot(self.vx, self.vy)

    @property
    def direction(self) -> float:
        """Direction en radians [-π, π]."""
        return math.atan2(self.vy, self.vx)


class CrowdAnalyzer:
    """
    Analyse les comportements collectifs de groupes de personnes.
    Détecte les attroupements suspects et les mouvements de panique.
    """

    def __init__(self):
        # Historique des positions par personne pour calculer les vélocités
        self._prev_positions: dict[int, tuple[float, float]] = {}
        # Historique des mouvements pour l'analyse temporelle
        self._motion_history: deque = deque(maxlen=30)

        # États de persistance pour éviter les faux positifs
        self._crowd_frames: int = 0     # Frames consécutives d'attroupement
        self._panic_frames: int = 0     # Frames consécutives de panique
        self._crowd_alert_sent: bool = False
        self._panic_alert_sent: bool = False

        # Seuils depuis thresholds.yaml
        crowd_cfg = thresholds.crowd
        self._min_persons_crowd    = crowd_cfg.get("min_persons", 4)
        self._proximity_threshold  = crowd_cfg.get("proximity_threshold", 0.15)
        self._agitation_speed      = crowd_cfg.get("agitation_speed", 5.0)

        panic_cfg = thresholds.panic
        self._speed_threshold      = panic_cfg.get("speed_threshold", 12.0)
        self._direction_consensus  = panic_cfg.get("direction_consensus", 0.70)
        self._min_running_persons  = panic_cfg.get("min_running_persons", 3)
        self._analysis_window      = panic_cfg.get("analysis_window", 30)
        # Frames de confirmation avant alerte (évite les faux positifs)
        self._confirmation_frames  = 5

    def update(
        self,
        persons: list[TrackedPerson],
        frame_w: int,
        frame_h: int,
    ) -> tuple[bool, bool]:
        """
        Analyse la frame courante pour détecter attroupement et panique.

        Args:
            persons : personnes trackées cette frame
            frame_w : largeur frame (pour normalisation)
            frame_h : hauteur frame (pour normalisation)

        Returns:
            Tuple (crowd_alert, panic_alert) — True si alerte déclenchée
        """
        if len(persons) < 2:
            # Pas assez de personnes pour les comportements collectifs
            self._reset_states()
            return False, False

        # ── Calculer les vecteurs de mouvement ────────────────────
        motions = self._compute_motions(persons, frame_w, frame_h)
        self._motion_history.append(motions)

        # ── UC4 : Détection d'attroupement ────────────────────────
        crowd_detected = self._detect_crowd(motions, frame_w, frame_h)

        # ── UC9 : Détection de panique ────────────────────────────
        panic_detected = self._detect_panic(motions)

        # ── Confirmation temporelle (N frames) ────────────────────
        crowd_alert = self._confirm_crowd(crowd_detected)
        panic_alert = self._confirm_panic(panic_detected)

        # Mettre à jour les positions précédentes
        self._prev_positions = {
            m.track_id: (m.cx, m.cy) for m in motions
        }

        return crowd_alert, panic_alert

    def _compute_motions(
        self,
        persons: list[TrackedPerson],
        frame_w: int,
        frame_h: int,
    ) -> list[PersonMotion]:
        """Calcule les vecteurs de mouvement pour chaque personne."""
        motions = []

        for person in persons:
            cx = person.bbox.center_x / frame_w
            cy = person.bbox.center_y / frame_h

            # Calculer la vélocité si la position précédente est connue
            vx = vy = 0.0
            if person.track_id in self._prev_positions:
                prev_cx, prev_cy = self._prev_positions[person.track_id]
                # Vélocité en pixels (dénormalisée pour avoir des valeurs lisibles)
                vx = (cx - prev_cx) * frame_w
                vy = (cy - prev_cy) * frame_h

            motions.append(PersonMotion(
                track_id=person.track_id,
                cx=cx, cy=cy, vx=vx, vy=vy,
            ))

        return motions

    def _detect_crowd(
        self,
        motions: list[PersonMotion],
        frame_w: int,
        frame_h: int,
    ) -> bool:
        """
        Détecte un attroupement suspect.

        Critères (3 niveaux) :
          1. Au moins N personnes présentes
          2. Distance moyenne entre personnes < seuil (groupe dense)
          3. Vitesse moyenne élevée (agitation)
        """
        if len(motions) < self._min_persons_crowd:
            return False

        # ── Critère 2 : densité du groupe ──────────────────────────
        n = len(motions)
        total_dist = 0.0
        pair_count = 0

        for i in range(n):
            for j in range(i + 1, n):
                dist = math.hypot(
                    motions[i].cx - motions[j].cx,
                    motions[i].cy - motions[j].cy,
                )
                total_dist += dist
                pair_count += 1

        avg_dist = total_dist / pair_count if pair_count > 0 else float("inf")
        is_dense = avg_dist < self._proximity_threshold

        # ── Critère 3 : agitation ──────────────────────────────────
        avg_speed = sum(m.speed for m in motions) / n
        is_agitated = avg_speed > self._agitation_speed

        return is_dense and is_agitated

    def _detect_panic(self, motions: list[PersonMotion]) -> bool:
        """
        Détecte un mouvement de panique.
        Source : UMN dataset — consensus directionnel + vitesse élevée

        Critères :
          1. Vitesse élevée (personnes courant)
          2. Consensus directionnel > 70% (même direction)
          3. Nombre minimum de personnes concernées
        """
        if not motions:
            return False

        # ── Critère 1 : identifier les personnes courant ──────────
        running = [m for m in motions if m.speed > self._speed_threshold]

        if len(running) < self._min_running_persons:
            return False

        # ── Critère 2 : consensus directionnel ────────────────────
        # Diviser les directions en 8 secteurs de 45°
        directions = [m.direction for m in running]

        # Secteur dominant
        sector_size = math.pi / 4  # 45 degrés
        sector_counts = [0] * 8

        for d in directions:
            # Normaliser en [0, 2π]
            d_normalized = d % (2 * math.pi)
            sector = int(d_normalized / sector_size) % 8
            sector_counts[sector] += 1

        max_sector_count = max(sector_counts)
        consensus = max_sector_count / len(running)

        if consensus >= self._direction_consensus:
            logger.debug(
                f"Panique détectée : {len(running)} personnes courant, "
                f"consensus directionnel {consensus:.0%}"
            )
            return True

        return False

    def _confirm_crowd(self, detected: bool) -> bool:
        """Validation temporelle pour l'attroupement."""
        if detected:
            self._crowd_frames += 1
        else:
            self._crowd_frames = max(0, self._crowd_frames - 1)
            self._crowd_alert_sent = False

        if (self._crowd_frames >= self._confirmation_frames
                and not self._crowd_alert_sent):
            self._crowd_alert_sent = True
            logger.warning(f"Attroupement suspect confirmé ({self._crowd_frames} frames)")
            return True

        return False

    def _confirm_panic(self, detected: bool) -> bool:
        """Validation temporelle pour la panique."""
        if detected:
            self._panic_frames += 1
        else:
            self._panic_frames = max(0, self._panic_frames - 1)
            self._panic_alert_sent = False

        if (self._panic_frames >= self._confirmation_frames
                and not self._panic_alert_sent):
            self._panic_alert_sent = True
            logger.warning(f"Mouvement de panique confirmé ({self._panic_frames} frames)")
            return True

        return False

    def _reset_states(self) -> None:
        """Remet à zéro les compteurs de confirmation."""
        self._crowd_frames = 0
        self._panic_frames = 0
        self._crowd_alert_sent = False
        self._panic_alert_sent = False

    def reset(self) -> None:
        """Réinitialise complet (changement de caméra)."""
        self._prev_positions.clear()
        self._motion_history.clear()
        self._reset_states()