# ──────────────────────────────────────────────────────────────────────────────
# detectors/person_classifier.py
#
# Classification enfant / adulte et détection d'enfant laissé seul (UC6).
#
# Approche : règles heuristiques basées sur des données anthropométriques
# publiées (Standards OMS, ratios anatomiques classiques).
# Aucun dataset d'entraînement spécifique nécessaire.
#
# Les 3 critères utilisés :
#   1. Ratio hauteur bbox / hauteur frame   < 0.35  → enfant probable
#   2. Ratio tête/corps (MediaPipe)         > 0.20  → enfant probable
#   3. Largeur épaules normalisée           < 0.18  → enfant probable
#
# Décision : score ≥ 2 sur 3 → classifié comme enfant
# Source : Standards OMS (6-10 ans : 115-140 cm, ratio tête/corps 1/5 à 1/6)
# ──────────────────────────────────────────────────────────────────────────────

from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from detectors.yolo_detector import TrackedPerson
from detectors.pose_analyzer import PoseResult, KP
from config.settings import thresholds


@dataclass
class PersonClass:
    """Classification d'une personne (enfant ou adulte)."""
    track_id: int
    is_child: bool
    score: int              # Score sur 3 critères
    confidence: float       # Confiance de la classification [0.0 - 1.0]
    # Détail des critères pour le débogage
    criterion_bbox: bool = False
    criterion_head: bool = False
    criterion_shoulders: bool = False


@dataclass
class ChildAloneState:
    """
    Suivi d'un enfant potentiellement laissé seul.
    Démarre un timer dès qu'un adulte s'éloigne.
    """
    child_id: int
    alone_frames: int = 0       # Frames passées seul
    last_adult_id: Optional[int] = None  # Dernier adulte associé
    alert_sent: bool = False


class PersonClassifier:
    """
    Classifie les personnes en enfant/adulte et détecte les enfants seuls.

    Limitations connues (documentées) :
      - Adultes de petite taille peuvent être classés enfants
      - Personnes en fauteuil roulant peuvent fausser le ratio bbox
      - Le seuil shoulder_width dépend de la distance à la caméra
        → calibration recommandée lors de l'installation
    """

    def __init__(self):
        # États des enfants seuls détectés
        self._child_states: dict[int, ChildAloneState] = {}

        # Seuils depuis thresholds.yaml
        cfg = thresholds.child_alone
        self._height_ratio_threshold   = cfg.get("height_ratio_threshold", 0.35)
        self._head_body_ratio_threshold = cfg.get("head_body_ratio", 0.20)
        self._shoulder_width_threshold  = cfg.get("shoulder_width_threshold", 0.18)
        self._min_score                 = cfg.get("min_score", 2)
        # Frames avant alerte (fps × secondes)
        self._alone_frames_threshold = int(
            cfg.get("alone_time_seconds", 300) * 10  # Assume 10 FPS
        )

    def classify_persons(
        self,
        persons: list[TrackedPerson],
        pose_results: list[PoseResult],
        frame_h: int,
        frame_w: int,
    ) -> list[PersonClass]:
        """
        Classifie chaque personne détectée en enfant ou adulte.

        Args:
            persons      : personnes trackées par DeepSORT
            pose_results : résultats d'analyse de posture MediaPipe
            frame_h      : hauteur de la frame
            frame_w      : largeur de la frame

        Returns:
            Liste des classifications
        """
        # Indexer les poses par track_id pour accès rapide
        pose_by_id = {p.track_id: p for p in pose_results}

        classifications = []

        for person in persons:
            pose = pose_by_id.get(person.track_id)
            classification = self._classify_one(person, pose, frame_h, frame_w)
            classifications.append(classification)

        return classifications

    def _classify_one(
        self,
        person: TrackedPerson,
        pose: Optional[PoseResult],
        frame_h: int,
        frame_w: int,
    ) -> PersonClass:
        """
        Classifie une seule personne selon les 3 critères anthropométriques.
        """
        score = 0
        c_bbox = c_head = c_shoulders = False

        # ── Critère 1 : ratio hauteur bbox / hauteur frame ────────
        # Un enfant occupe moins de 35% de la hauteur de l'image
        # Source : données OMS — enfant 6-10 ans ~115-140 cm
        bbox_height_ratio = person.bbox.height / frame_h
        if bbox_height_ratio < self._height_ratio_threshold:
            score += 1
            c_bbox = True

        if pose and len(pose.keypoints) >= 29:
            kps = pose.keypoints

            # ── Critère 2 : ratio tête / corps ───────────────────
            # Enfant : tête représente ~1/5 de la hauteur totale
            # Adulte : tête représente ~1/7 à 1/8 de la hauteur totale
            if pose.head_body_ratio > self._head_body_ratio_threshold:
                score += 1
                c_head = True

            # ── Critère 3 : largeur des épaules normalisée ────────
            # Données OMS : enfant 6-10 ans → épaules ~26-34 cm
            # Adulte      : épaules ~38-50 cm
            l_shoulder = kps[KP.LEFT_SHOULDER]
            r_shoulder = kps[KP.RIGHT_SHOULDER]

            if l_shoulder.confidence > 0.3 and r_shoulder.confidence > 0.3:
                shoulder_width = abs(r_shoulder.x - l_shoulder.x)
                if shoulder_width < self._shoulder_width_threshold:
                    score += 1
                    c_shoulders = True

        # Confiance proportionnelle au score
        confidence = score / 3.0
        is_child   = score >= self._min_score

        return PersonClass(
            track_id=person.track_id,
            is_child=is_child,
            score=score,
            confidence=confidence,
            criterion_bbox=c_bbox,
            criterion_head=c_head,
            criterion_shoulders=c_shoulders,
        )

    def detect_child_alone(
        self,
        classifications: list[PersonClass],
    ) -> list[int]:
        """
        Détecte les enfants laissés seuls (UC6).

        Logique :
          - Un enfant est "accompagné" si un adulte est présent dans la scène
          - Si tous les adultes quittent la scène → timer démarre pour chaque enfant
          - Alerte si timer > seuil configuré (5, 10 ou 30 minutes)

        Returns:
            Liste des track_ids des enfants pour lesquels envoyer une alerte
        """
        children = [c for c in classifications if c.is_child]
        adults   = [c for c in classifications if not c.is_child]

        adult_present = len(adults) > 0
        alert_ids     = []

        for child in children:
            state = self._child_states.setdefault(
                child.track_id,
                ChildAloneState(child_id=child.track_id)
            )

            if adult_present:
                # Adulte présent → enfant accompagné, reset du timer
                state.alone_frames = 0
                state.alert_sent   = False
                if adults:
                    state.last_adult_id = adults[0].track_id
            else:
                # Aucun adulte → incrémenter le timer
                state.alone_frames += 1

                if (state.alone_frames >= self._alone_frames_threshold
                        and not state.alert_sent):
                    state.alert_sent = True
                    alert_ids.append(child.track_id)
                    minutes = state.alone_frames / (10 * 60)  # Assume 10 FPS
                    logger.warning(
                        f"Enfant seul détecté : personne #{child.track_id} "
                        f"(depuis ~{minutes:.1f} min)"
                    )

        # Nettoyer les états des enfants ayant quitté la scène
        active_child_ids = {c.track_id for c in children}
        self._child_states = {
            k: v for k, v in self._child_states.items()
            if k in active_child_ids
        }

        return alert_ids

    def reset(self) -> None:
        """Réinitialise tous les états."""
        self._child_states.clear()

    def calibrate_shoulder_threshold(self, reference_adult_width: float) -> None:
        """
        Calibre le seuil de largeur des épaules à partir d'un adulte de référence.
        À appeler lors de l'installation avec un adulte connu devant la caméra.

        Args:
            reference_adult_width : largeur épaules normalisée d'un adulte (0.0-1.0)
        """
        # Seuil = 75% de la largeur d'un adulte
        self._shoulder_width_threshold = reference_adult_width * 0.75
        logger.info(
            f"Seuil épaules calibré : {self._shoulder_width_threshold:.3f} "
            f"(référence adulte : {reference_adult_width:.3f})"
        )