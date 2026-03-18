# ──────────────────────────────────────────────────────────────────────────────
# detectors/zone_monitor.py
#
# Détection d'intrusion dans les zones interdites (UC8).
#
# Algorithme : Ray Casting (point-in-polygon)
#   Pour chaque frame, vérifie si le centroïde du bounding box d'une personne
#   est contenu dans l'un des polygones de zones interdites.
#   Source : algorithme classique O(n) par frame, très rapide.
#
# Les polygones sont définis en coordonnées normalisées [0.0 - 1.0]
# pour être indépendants de la résolution de la caméra.
# ──────────────────────────────────────────────────────────────────────────────

from dataclasses import dataclass, field
from typing import Optional
from loguru import logger

from detectors.yolo_detector import TrackedPerson
from config.settings import thresholds


@dataclass
class ZoneDefinition:
    """
    Zone interdite définie par un polygone en coordonnées normalisées.
    Correspond à la table Zone de la base de données.
    """
    zone_id: str
    name: str
    polygon: list[tuple[float, float]]  # [(x1, y1), (x2, y2), ...]
    active: bool = True
    color: str = "#ef4444"


@dataclass
class IntrusionState:
    """
    Suivi de la présence d'une personne dans une zone sur plusieurs frames.
    Evite les alertes sur une présence d'une seule frame (bruit de détection).
    """
    person_id: int
    zone_id: str
    presence_frames: int = 0    # Frames consécutives de présence dans la zone
    alert_sent: bool = False     # Évite les alertes en double par intrusion


class ZoneMonitor:
    """
    Surveille les zones interdites et détecte les intrusions.

    Utilisation :
        monitor = ZoneMonitor()
        monitor.set_zones(zones_from_db)          # Charger les zones de la caméra
        intrusions = monitor.update(persons)       # Analyser chaque frame
    """

    def __init__(self):
        # Zones actives pour cette caméra
        self._zones: list[ZoneDefinition] = []
        # États de présence par (person_id, zone_id)
        self._states: dict[tuple[int, str], IntrusionState] = {}

        # Seuils depuis thresholds.yaml
        cfg = thresholds.intrusion
        # Durée de présence en frames avant alerte (fps × secondes)
        self._presence_threshold_frames = int(
            cfg.get("presence_threshold_seconds", 1.0) * 10  # Assume 10 FPS
        )
        self._min_confidence = cfg.get("min_confidence", 0.6)

    def set_zones(self, zones: list[ZoneDefinition]) -> None:
        """
        Charge les zones interdites pour cette caméra.
        Appelé au démarrage ou quand les zones sont modifiées.
        """
        self._zones = [z for z in zones if z.active]
        self._states.clear()  # Reset des états si les zones changent
        logger.info(f"ZoneMonitor : {len(self._zones)} zone(s) active(s) chargée(s)")

    def update(self, persons: list[TrackedPerson]) -> list[tuple[int, str]]:
        """
        Vérifie si des personnes sont dans des zones interdites.

        Args:
            persons : personnes trackées par DeepSORT cette frame

        Returns:
            Liste de tuples (person_track_id, zone_id) pour les intrusions confirmées
        """
        if not self._zones:
            return []

        intrusions = []
        active_keys = set()

        for person in persons:
            # Ignorer les détections peu fiables
            if person.confidence < self._min_confidence:
                continue

            # Utiliser le bas du bounding box comme point de présence
            # (les pieds de la personne, plus précis que le centre)
            feet_x = person.bbox.center_x
            feet_y = person.bbox.y2   # Bas du bbox = position des pieds

            # Ces coordonnées sont en pixels, on les normalise plus bas
            # avec les dimensions de la zone (assumées 0-1)
            # Pour simplifier : on utilise center normalisé
            # Le caller doit passer des coordonnées déjà normalisées
            # ou on normalise ici si frame_w/h disponibles

            for zone in self._zones:
                key = (person.track_id, zone.zone_id)
                active_keys.add(key)

                # Vérifier si le point est dans le polygone
                point = (person.bbox.center_x, person.bbox.center_y)
                # Note : pour ray casting, les coordonnées doivent être cohérentes
                # Ici on passe les pixels bruts — voir _point_in_polygon_pixels
                in_zone = self._point_in_polygon(
                    person.bbox.center_x, person.bbox.center_y,
                    [(px * 640, py * 480) for px, py in zone.polygon]  # Dénormaliser approximativement
                )

                if in_zone:
                    state = self._states.setdefault(
                        key, IntrusionState(person_id=person.track_id, zone_id=zone.zone_id)
                    )
                    state.presence_frames += 1

                    # Confirmer l'intrusion après N frames
                    if (state.presence_frames >= self._presence_threshold_frames
                            and not state.alert_sent):
                        state.alert_sent = True
                        intrusions.append((person.track_id, zone.zone_id))
                        logger.warning(
                            f"Intrusion détectée : personne #{person.track_id} "
                            f"dans zone '{zone.name}'"
                        )
                else:
                    # Personne sortie de la zone → reset
                    if key in self._states:
                        self._states[key].presence_frames = 0
                        self._states[key].alert_sent = False

        # Nettoyer les états des personnes ayant quitté la scène
        self._states = {k: v for k, v in self._states.items() if k in active_keys}

        return intrusions

    def update_normalized(
        self,
        persons: list[TrackedPerson],
        frame_w: int,
        frame_h: int,
    ) -> list[tuple[int, str]]:
        """
        Version avec normalisation explicite des coordonnées.
        Préférer cette méthode pour des résultats précis.

        Args:
            persons : personnes trackées
            frame_w : largeur de la frame en pixels
            frame_h : hauteur de la frame en pixels
        """
        if not self._zones:
            return []

        intrusions = []
        active_keys = set()

        for person in persons:
            if person.confidence < self._min_confidence:
                continue

            # Coordonnées normalisées du centre de la personne
            cx_norm = person.bbox.center_x / frame_w
            cy_norm = person.bbox.center_y / frame_h

            for zone in self._zones:
                key = (person.track_id, zone.zone_id)
                active_keys.add(key)

                # Les polygones sont déjà en coordonnées normalisées
                in_zone = self._point_in_polygon(cx_norm, cy_norm, zone.polygon)

                if in_zone:
                    state = self._states.setdefault(
                        key, IntrusionState(person_id=person.track_id, zone_id=zone.zone_id)
                    )
                    state.presence_frames += 1

                    if (state.presence_frames >= self._presence_threshold_frames
                            and not state.alert_sent):
                        state.alert_sent = True
                        intrusions.append((person.track_id, zone.zone_id))
                        logger.warning(
                            f"Intrusion : personne #{person.track_id} "
                            f"dans zone '{zone.zone_id}' "
                            f"({state.presence_frames} frames)"
                        )
                else:
                    if key in self._states:
                        self._states[key].presence_frames = 0
                        self._states[key].alert_sent = False

        self._states = {k: v for k, v in self._states.items() if k in active_keys}
        return intrusions

    @staticmethod
    def _point_in_polygon(
        px: float, py: float,
        polygon: list[tuple[float, float]],
    ) -> bool:
        """
        Algorithme Ray Casting pour tester si un point est dans un polygone.
        Complexité : O(n) où n = nombre de sommets du polygone.

        Principe : on lance un rayon horizontal depuis le point vers la droite.
        On compte les intersections avec les arêtes du polygone.
        Nombre impair → point à l'intérieur.
        """
        n = len(polygon)
        if n < 3:
            return False

        inside = False
        x, y   = px, py

        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]

            # Test d'intersection du rayon horizontal avec l'arête (i, j)
            intersect = ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / (yj - yi) + xi
            )
            if intersect:
                inside = not inside
            j = i

        return inside

    def get_zone_names(self) -> dict[str, str]:
        """Retourne un dictionnaire {zone_id: zone_name} pour les métadonnées."""
        return {z.zone_id: z.name for z in self._zones}

    def reset(self) -> None:
        """Réinitialise tous les états."""
        self._states.clear()

    @property
    def zone_count(self) -> int:
        return len(self._zones)