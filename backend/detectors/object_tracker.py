# ──────────────────────────────────────────────────────────────────────────────
# detectors/object_tracker.py
#
# Détection de bagages abandonnés (UC5).
#
# Algorithme basé sur la littérature (Preprints.org 2025, YOLOv11) :
#   1. Un objet (sac, valise) est détecté par YOLOv8
#   2. Il est associé à un propriétaire présumé (personne la plus proche)
#   3. Si le propriétaire s'éloigne au-delà du rayon d'association → timer démarre
#   4. Si l'objet reste immobile > N frames sans propriétaire → ALERTE
#
# Paramètre clé : rayon d'association (owner_radius)
# Un bagage est considéré "surveillé" tant qu'une personne est dans ce rayon.
# ──────────────────────────────────────────────────────────────────────────────

import math
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from detectors.yolo_detector import TrackedPerson, TrackedObject
from config.settings import thresholds


@dataclass
class AbandonedCandidate:
    """
    État d'un objet potentiellement abandonné.
    Suivi frame par frame jusqu'à confirmation ou annulation.
    """
    object_id: int          # ID interne de l'objet
    class_name: str         # "backpack", "suitcase", "handbag"
    static_frames: int = 0  # Frames d'immobilité consécutives
    owner_id: Optional[int] = None   # ID DeepSORT du dernier propriétaire
    owner_present: bool = True       # Propriétaire encore dans le rayon
    alert_sent: bool = False         # Évite les alertes en double
    # Position du centre de l'objet (normalisée) pour détecter l'immobilité
    last_cx: float = 0.0
    last_cy: float = 0.0


class ObjectTracker:
    """
    Surveille les objets (bagages, sacs) pour détecter les abandons.

    Stratégie anti faux positifs (deux niveaux) :
      - Association propriétaire : ignore les objets dont le propriétaire est proche
      - Validation temporelle   : N frames d'immobilité avant alerte
    """

    def __init__(self):
        # État des candidats par ID d'objet
        self._candidates: dict[int, AbandonedCandidate] = {}
        self._next_id = 0   # Compteur d'IDs internes

        # Seuils depuis thresholds.yaml
        cfg = thresholds.abandoned_object
        self._static_frames_threshold = cfg.get("static_frames_threshold", 150)
        self._owner_radius            = cfg.get("owner_radius", 0.25)
        self._min_area                = cfg.get("min_area", 2000)

    def update(
        self,
        objects: list[TrackedObject],
        persons: list[TrackedPerson],
        frame_w: int,
        frame_h: int,
    ) -> list[int]:
        """
        Met à jour l'état des objets suivis et retourne les IDs abandonnés.

        Args:
            objects  : objets détectés par YOLOv8 cette frame
            persons  : personnes trackées par DeepSORT cette frame
            frame_w  : largeur de la frame (pour normalisation)
            frame_h  : hauteur de la frame (pour normalisation)

        Returns:
            Liste des IDs internes d'objets confirmés comme abandonnés
        """
        abandoned_ids = []

        # ── Associer chaque objet à un propriétaire présumé ──────
        for obj in objects:
            # Ignorer les petits objets (bruit de détection)
            if obj.bbox.area < self._min_area:
                continue

            # Centre normalisé de l'objet
            cx = obj.bbox.center_x / frame_w
            cy = obj.bbox.center_y / frame_h

            # Trouver le candidat existant ou créer un nouveau
            candidate = self._find_or_create(obj.track_id, obj.class_name, cx, cy)

            # ── Chercher un propriétaire dans le rayon ───────────
            nearest_person_id, distance = self._find_nearest_person(
                cx, cy, persons, frame_w, frame_h
            )

            if distance <= self._owner_radius:
                # Propriétaire présent → objet surveillé, reset du timer
                candidate.owner_id      = nearest_person_id
                candidate.owner_present = True
                candidate.static_frames = 0
                candidate.alert_sent    = False
            else:
                # Propriétaire absent ou trop loin
                candidate.owner_present = False

                # Vérifier si l'objet est immobile (variation de position < seuil)
                movement = math.hypot(cx - candidate.last_cx, cy - candidate.last_cy)
                if movement < 0.01:
                    # Objet statique → incrémenter le timer
                    candidate.static_frames += 1
                else:
                    # Objet a bougé → reset (probablement porté par quelqu'un)
                    candidate.static_frames = 0

                # ── Vérifier si le seuil est dépassé ─────────────
                if (candidate.static_frames >= self._static_frames_threshold
                        and not candidate.alert_sent):
                    candidate.alert_sent = True
                    abandoned_ids.append(candidate.object_id)
                    logger.warning(
                        f"Bagage abandonné détecté : {obj.class_name} "
                        f"(immobile depuis {candidate.static_frames} frames)"
                    )

            # Mettre à jour la position
            candidate.last_cx = cx
            candidate.last_cy = cy

        # Nettoyer les objets qui ont disparu de la scène
        current_ids = {obj.track_id for obj in objects}
        self._candidates = {
            k: v for k, v in self._candidates.items()
            if k in current_ids
        }

        return abandoned_ids

    def _find_or_create(
        self, track_id: int, class_name: str, cx: float, cy: float
    ) -> AbandonedCandidate:
        """Retrouve un candidat existant ou en crée un nouveau."""
        if track_id not in self._candidates:
            self._candidates[track_id] = AbandonedCandidate(
                object_id=track_id,
                class_name=class_name,
                last_cx=cx,
                last_cy=cy,
            )
        return self._candidates[track_id]

    def _find_nearest_person(
        self,
        obj_cx: float, obj_cy: float,
        persons: list[TrackedPerson],
        frame_w: int, frame_h: int,
    ) -> tuple[Optional[int], float]:
        """
        Trouve la personne la plus proche de l'objet.
        Retourne (track_id, distance_normalisée).
        Distance = inf si aucune personne présente.
        """
        min_dist = float("inf")
        nearest_id = None

        for person in persons:
            pcx = person.bbox.center_x / frame_w
            pcy = person.bbox.center_y / frame_h
            dist = math.hypot(obj_cx - pcx, obj_cy - pcy)

            if dist < min_dist:
                min_dist = dist
                nearest_id = person.track_id

        return nearest_id, min_dist

    def get_candidate_info(self, object_id: int) -> Optional[AbandonedCandidate]:
        """Retourne l'état d'un candidat pour les métadonnées de l'alerte."""
        return self._candidates.get(object_id)

    def reset(self) -> None:
        """Réinitialise tous les états (changement de caméra, redémarrage)."""
        self._candidates.clear()
        logger.debug("ObjectTracker réinitialisé")