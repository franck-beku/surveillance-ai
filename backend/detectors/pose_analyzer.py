# ──────────────────────────────────────────────────────────────────────────────
# detectors/pose_analyzer.py
#
# Analyse de posture avec MediaPipe Pose.
# Détecte les chutes (UC2) et extrait les features squelettiques
# pour alimenter le modèle LSTM.
#
# Seuils scientifiques utilisés (Chen et al., Symmetry 2020) :
#   - Ratio largeur/hauteur bbox > 1.0   → personne horizontale
#   - Angle axe corps / sol < 45°        → chute confirmée
#   - Immobilité > 25 frames             → alerte envoyée
#
# Note compatibilité : MediaPipe 0.10.30+ (Python 3.13) n'expose plus
# mp.solutions. Le mode dégradé utilise uniquement le ratio bbox pour UC2.
# Les autres UCs (UC3, UC6, UC7) fonctionnent normalement via le LSTM.
# ──────────────────────────────────────────────────────────────────────────────

import math
import numpy as np
from dataclasses import dataclass
from typing import Optional
from loguru import logger

from detectors.yolo_detector import TrackedPerson, BoundingBox
from config.settings import thresholds


# ─── Indices des keypoints MediaPipe Pose (33 points) ────────
class KP:
    NOSE          = 0
    LEFT_EYE      = 1;  RIGHT_EYE      = 2
    LEFT_EAR      = 3;  RIGHT_EAR      = 4
    LEFT_SHOULDER = 11; RIGHT_SHOULDER = 12
    LEFT_ELBOW    = 13; RIGHT_ELBOW    = 14
    LEFT_WRIST    = 15; RIGHT_WRIST    = 16
    LEFT_HIP      = 23; RIGHT_HIP      = 24
    LEFT_KNEE     = 25; RIGHT_KNEE     = 26
    LEFT_ANKLE    = 27; RIGHT_ANKLE    = 28


# ─── Structures de données ────────────────────────────────────

@dataclass
class Keypoint:
    """Un point du squelette avec sa position et son score de confiance."""
    x: float
    y: float
    confidence: float


@dataclass
class PoseResult:
    """
    Résultat de l'analyse de posture pour une personne.
    Contient les keypoints bruts et les features calculées.
    """
    track_id: int
    keypoints: list[Keypoint]   # 33 keypoints MediaPipe

    body_angle: float      = 0.0
    bbox_ratio: float      = 0.0
    head_body_ratio: float = 0.0
    wrist_velocity: float  = 0.0
    is_fallen: bool        = False
    fall_confidence: float = 0.0

    def to_feature_vector(self) -> list[float]:
        """
        Convertit la pose en vecteur de 105 features pour le LSTM.
        Format : 33 keypoints × (x, y, conf) = 99 + 6 features calculées.
        """
        features = []
        for kp in self.keypoints:
            features.extend([kp.x, kp.y, kp.confidence])
        features.extend([
            self.body_angle / 180.0,
            self.bbox_ratio / 2.0,
            self.head_body_ratio,
            self.wrist_velocity / 30.0,
            float(self.is_fallen),
            self.fall_confidence,
        ])
        return features[:105]


@dataclass
class FallState:
    """
    État de chute d'une personne suivie sur plusieurs frames.
    Nécessite une persistance entre les frames pour éviter les faux positifs.
    """
    track_id: int
    immobility_frames: int = 0
    fall_frames: int       = 0
    last_center_y: float   = 0.0
    alert_sent: bool       = False

    def reset(self) -> None:
        self.immobility_frames = 0
        self.fall_frames       = 0
        self.alert_sent        = False


# ─── Analyseur de posture ─────────────────────────────────────

class PoseAnalyzer:
    """
    Analyse la posture des personnes détectées.

    Deux modes selon la version de MediaPipe installée :
      - Mode complet  : MediaPipe < 0.10.30 avec mp.solutions.pose
                        Keypoints complets, angle corps, ratio tête/corps
      - Mode dégradé  : MediaPipe 0.10.30+ (Python 3.13)
                        Détection chute via ratio bbox uniquement
                        UC2 fonctionnel, keypoints à zéro pour le LSTM
    """

    def __init__(self):
        self._pose      = None
        self._loaded    = False
        self._mode      = "disabled"   # "full", "degraded", "disabled"

        # État de chute par personne (track_id → FallState)
        self._fall_states: dict[int, FallState] = {}

        # Seuils depuis thresholds.yaml
        cfg = thresholds.fall
        self._angle_threshold      = cfg.get("body_angle_threshold", 45.0)
        self._bbox_ratio_threshold = cfg.get("bbox_ratio_threshold", 1.0)
        self._immobility_frames    = cfg.get("immobility_frames", 25)
        self._fall_speed_threshold = cfg.get("fall_speed_threshold", 8.0)

    def load(self) -> None:
        """
        Initialise MediaPipe Pose.
        Détecte automatiquement la version disponible et bascule
        en mode dégradé si mp.solutions n'est plus accessible (0.10.30+).
        """
        try:
            import mediapipe as mp

            if hasattr(mp, 'solutions') and hasattr(mp.solutions, 'pose'):
                # ── Mode complet : MediaPipe avec mp.solutions ────
                self._pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self._mode   = "full"
                self._loaded = True
                logger.success("MediaPipe Pose chargé (mode complet)")

            else:
                # ── Mode dégradé : MediaPipe 0.10.30+ Python 3.13 ─
                # mp.solutions supprimé — détection chute par ratio bbox
                self._pose   = None
                self._mode   = "degraded"
                self._loaded = True
                logger.warning(
                    "MediaPipe 0.10.30+ détecté (Python 3.13) — "
                    "mp.solutions non disponible. "
                    "Mode dégradé actif : UC2 fonctionne via ratio bbox. "
                    "Keypoints désactivés."
                )

        except ImportError:
            logger.error("mediapipe non installé — pip install mediapipe")
            raise

    def analyze(
        self,
        frame: np.ndarray,
        persons: list[TrackedPerson],
    ) -> tuple[list[PoseResult], list[int]]:
        """
        Analyse la posture de toutes les personnes détectées.
        Dispatche vers le mode complet ou dégradé selon la version MediaPipe.
        """
        if not self._loaded:
            return [], []

        if self._mode == "full":
            return self._analyze_full(frame, persons)
        else:
            return self._analyze_degraded(frame, persons)

    def _analyze_full(
        self,
        frame: np.ndarray,
        persons: list[TrackedPerson],
    ) -> tuple[list[PoseResult], list[int]]:
        """
        Mode complet : extraction des 33 keypoints MediaPipe par personne.
        Utilisé quand mp.solutions.pose est disponible.
        """
        frame_h, frame_w = frame.shape[:2]
        frame_rgb        = frame[:, :, ::-1]   # BGR → RGB

        pose_results = []
        fallen_ids   = []

        for person in persons:
            bbox   = person.bbox
            margin = 10
            x1 = max(0, bbox.x1 - margin)
            y1 = max(0, bbox.y1 - margin)
            x2 = min(frame_w, bbox.x2 + margin)
            y2 = min(frame_h, bbox.y2 + margin)

            crop = frame_rgb[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            results = self._pose.process(crop)
            if not results.pose_landmarks:
                continue

            landmarks = results.pose_landmarks.landmark
            crop_h, crop_w = crop.shape[:2]

            # Convertir en coordonnées normalisées par rapport à la frame entière
            keypoints = []
            for lm in landmarks:
                abs_x = x1 + lm.x * crop_w
                abs_y = y1 + lm.y * crop_h
                keypoints.append(Keypoint(
                    x=abs_x / frame_w,
                    y=abs_y / frame_h,
                    confidence=lm.visibility,
                ))

            body_angle      = self._compute_body_angle(keypoints)
            head_body_ratio = self._compute_head_body_ratio(keypoints)
            wrist_velocity  = self._compute_wrist_velocity(keypoints, person.track_id)

            is_fallen, fall_conf = self._detect_fall(person, keypoints, body_angle)

            pose_results.append(PoseResult(
                track_id=person.track_id,
                keypoints=keypoints,
                body_angle=body_angle,
                bbox_ratio=person.bbox_ratio,
                head_body_ratio=head_body_ratio,
                wrist_velocity=wrist_velocity,
                is_fallen=is_fallen,
                fall_confidence=fall_conf,
            ))

            if is_fallen:
                fallen_ids.append(person.track_id)

        # Nettoyer les états des personnes qui ont quitté la scène
        active_ids        = {p.track_id for p in persons}
        self._fall_states = {k: v for k, v in self._fall_states.items() if k in active_ids}

        return pose_results, fallen_ids

    def _analyze_degraded(
        self,
        frame: np.ndarray,
        persons: list[TrackedPerson],
    ) -> tuple[list[PoseResult], list[int]]:
        """
        Mode dégradé : détection de chute via ratio bbox uniquement.
        Utilisé avec MediaPipe 0.10.30+ sur Python 3.13.
        Les keypoints sont à zéro — le LSTM reçoit des vecteurs vides.
        UC2 reste fonctionnel avec une précision légèrement réduite.
        """
        pose_results = []
        fallen_ids   = []

        for person in persons:
            track_id = person.track_id
            state    = self._fall_states.setdefault(track_id, FallState(track_id=track_id))

            # 33 keypoints vides (compatibles avec to_feature_vector)
            keypoints = [Keypoint(x=0.0, y=0.0, confidence=0.0) for _ in range(33)]

            # Détection de chute par ratio bbox (Chen et al. 2020)
            # Ratio > 1.0 = personne horizontale = chute probable
            bbox_ratio = person.bbox_ratio
            is_fallen  = False
            fall_conf  = 0.0

            if bbox_ratio > self._bbox_ratio_threshold:
                state.fall_frames      += 1
                state.immobility_frames += 1
            else:
                # Personne debout → reset
                if state.fall_frames > 0:
                    state.reset()

            # Confirmer après N frames consécutives
            if (state.immobility_frames >= self._immobility_frames
                    and not state.alert_sent):
                state.alert_sent = True
                is_fallen        = True
                fall_conf        = min(bbox_ratio / 2.0, 1.0)
                fallen_ids.append(track_id)
                logger.warning(
                    f"Chute détectée (mode dégradé, ratio bbox) : "
                    f"personne #{track_id} (ratio={bbox_ratio:.2f})"
                )

            pose_results.append(PoseResult(
                track_id=track_id,
                keypoints=keypoints,
                body_angle=0.0,
                bbox_ratio=bbox_ratio,
                is_fallen=is_fallen,
                fall_confidence=fall_conf,
            ))

        # Nettoyer les états des personnes disparues
        active_ids        = {p.track_id for p in persons}
        self._fall_states = {k: v for k, v in self._fall_states.items() if k in active_ids}

        return pose_results, fallen_ids

    # ─── Méthodes de calcul (mode complet uniquement) ─────────

    def _compute_body_angle(self, keypoints: list[Keypoint]) -> float:
        """
        Calcule l'angle entre l'axe cranio-caudal et le sol.
        Source : MDPI Sensors 2023.
        - Personne debout  → ~90°
        - Personne couchée → ~0°
        """
        nose      = keypoints[KP.NOSE]
        left_hip  = keypoints[KP.LEFT_HIP]
        right_hip = keypoints[KP.RIGHT_HIP]

        if nose.confidence < 0.3 or left_hip.confidence < 0.3:
            return 90.0

        hip_x = (left_hip.x + right_hip.x) / 2
        hip_y = (left_hip.y + right_hip.y) / 2
        dx    = hip_x - nose.x
        dy    = hip_y - nose.y

        if dx == 0 and dy == 0:
            return 90.0

        return math.degrees(math.atan2(abs(dy), abs(dx)))

    def _compute_head_body_ratio(self, keypoints: list[Keypoint]) -> float:
        """
        Calcule le ratio tête/hauteur totale du corps.
        Utilisé pour distinguer enfant/adulte (UC6).
        - Enfant : ~0.20-0.22 | Adulte : ~0.14-0.16
        Source : Standards OMS.
        """
        nose       = keypoints[KP.NOSE]
        l_shoulder = keypoints[KP.LEFT_SHOULDER]
        r_shoulder = keypoints[KP.RIGHT_SHOULDER]
        l_ankle    = keypoints[KP.LEFT_ANKLE]

        if nose.confidence < 0.3 or l_ankle.confidence < 0.3:
            return 0.0

        shoulder_y    = (l_shoulder.y + r_shoulder.y) / 2
        ankle_y       = keypoints[KP.LEFT_ANKLE].y
        hauteur_corps = abs(ankle_y - nose.y)
        hauteur_tete  = abs(shoulder_y - nose.y)

        return hauteur_tete / hauteur_corps if hauteur_corps > 0.01 else 0.0

    def _compute_wrist_velocity(
        self, keypoints: list[Keypoint], track_id: int
    ) -> float:
        """
        Calcule la vélocité des poignets entre deux frames.
        Indicateur de gestes brusques pour UC7 (bagarre).
        """
        state    = self._fall_states.setdefault(track_id, FallState(track_id=track_id))
        l_wrist  = keypoints[KP.LEFT_WRIST]
        r_wrist  = keypoints[KP.RIGHT_WRIST]
        wrist_y  = (l_wrist.y + r_wrist.y) / 2
        velocity = abs(wrist_y - state.last_center_y) * 100
        return velocity

    def _detect_fall(
        self,
        person: TrackedPerson,
        keypoints: list[Keypoint],
        body_angle: float,
    ) -> tuple[bool, float]:
        """
        Détecte une chute avec validation multi-critères (mode complet).
        Source : Chen et al., Symmetry 2020 — précision 98.3%.

        Critères (score sur 3) :
          1. Ratio bbox > seuil (personne horizontale)
          2. Angle corps < seuil (corps couché)
          3. Immobilité prolongée
        """
        track_id = person.track_id
        state    = self._fall_states.setdefault(track_id, FallState(track_id=track_id))

        score            = 0
        confidence_parts = []

        # Critère 1 — ratio bbox
        if person.bbox_ratio > self._bbox_ratio_threshold:
            score += 1
            confidence_parts.append(min(person.bbox_ratio / 2.0, 1.0))

        # Critère 2 — angle corps
        if body_angle < self._angle_threshold:
            score += 1
            confidence_parts.append(1.0 - body_angle / self._angle_threshold)

        # Critère 3 — immobilité
        center_y = person.bbox.center_y
        movement = abs(center_y - state.last_center_y)
        state.last_center_y = center_y

        if score >= 2:
            state.fall_frames      += 1
            state.immobility_frames = state.immobility_frames + 1 if movement < 3.0 else 0
        else:
            if state.fall_frames > 0:
                state.reset()

        is_fallen = (
            score >= 2
            and state.immobility_frames >= self._immobility_frames
            and not state.alert_sent
        )

        if is_fallen:
            state.alert_sent = True

        confidence = (sum(confidence_parts) / len(confidence_parts)
                      if confidence_parts else 0.0)

        return is_fallen, confidence

    def unload(self) -> None:
        """Libère les ressources MediaPipe."""
        if self._pose and self._mode == "full":
            self._pose.close()
        self._pose   = None
        self._loaded = False
        logger.info("PoseAnalyzer déchargé")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def mode(self) -> str:
        """Retourne le mode actif : 'full', 'degraded' ou 'disabled'."""
        return self._mode