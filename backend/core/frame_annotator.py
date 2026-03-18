# ──────────────────────────────────────────────────────────────────────────────
# core/frame_annotator.py
#
# Dessine les overlays visuels sur les frames vidéo :
#   - Bounding boxes des personnes (couleur selon état)
#   - IDs DeepSORT
#   - Badges d'alerte (CHUTE, BAGARRE, etc.)
#   - Contours des zones interdites
#   - Indicateurs de statut (FPS, nb personnes)
# ──────────────────────────────────────────────────────────────────────────────

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional

from detectors.yolo_detector import TrackedPerson, BoundingBox
from detectors.zone_monitor import ZoneDefinition


# ─── Couleurs BGR (OpenCV utilise BGR, pas RGB) ───────────────
class Colors:
    WHITE   = (255, 255, 255)
    BLACK   = (0,   0,   0)
    GREEN   = (50,  205, 50)    # Personne normale
    YELLOW  = (0,   220, 220)   # Attention
    RED     = (50,  50,  220)   # Alerte critique
    ORANGE  = (0,   140, 255)   # Alerte haute
    BLUE    = (230, 100, 30)    # Information
    PURPLE  = (200, 50,  150)   # Zone interdite
    GRAY    = (120, 120, 120)   # Inactif


# ─── Couleur par type d'alerte ────────────────────────────────
ALERT_COLORS = {
    "fall":        Colors.RED,
    "fight":       Colors.RED,
    "panic":       Colors.RED,
    "intrusion":   Colors.ORANGE,
    "child_alone": Colors.ORANGE,
    "following":   Colors.ORANGE,
    "crowd":       Colors.YELLOW,
    "abandoned":   Colors.YELLOW,
    "loitering":   Colors.BLUE,
}

ALERT_LABELS = {
    "fall":        "CHUTE",
    "fight":       "BAGARRE",
    "panic":       "PANIQUE",
    "intrusion":   "INTRUSION",
    "child_alone": "ENFANT SEUL",
    "following":   "FILATURE",
    "crowd":       "ATTROUPEMENT",
    "abandoned":   "BAGAGE",
    "loitering":   "ERRANCE",
}


class FrameAnnotator:
    """
    Ajoute les overlays visuels sur les frames avant envoi au frontend.

    Toutes les méthodes modifient la frame en place (in-place) pour
    éviter les copies inutiles et optimiser la performance.
    """

    def __init__(self):
        # Police OpenCV
        self._font       = cv2.FONT_HERSHEY_SIMPLEX
        self._font_scale = 0.5
        self._thickness  = 1

    def annotate(
        self,
        frame: np.ndarray,
        persons: list[TrackedPerson],
        active_alerts: dict[int, str],    # {track_id: event_type}
        zones: list[ZoneDefinition],
        fps: float = 0.0,
    ) -> np.ndarray:
        """
        Annotation complète d'une frame.

        Args:
            frame         : image BGR à annoter (modifiée en place)
            persons       : personnes détectées
            active_alerts : alertes actives par personne
            zones         : zones interdites à afficher
            fps           : FPS courant pour l'overlay de statut

        Returns:
            La frame annotée (même objet modifié en place)
        """
        # Dessiner dans l'ordre : zones → personnes → statut
        self._draw_zones(frame, zones)
        self._draw_persons(frame, persons, active_alerts)
        self._draw_status_bar(frame, len(persons), fps)

        return frame

    def _draw_persons(
        self,
        frame: np.ndarray,
        persons: list[TrackedPerson],
        active_alerts: dict[int, str],
    ) -> None:
        """
        Dessine les bounding boxes et labels des personnes.
        Couleur verte = normal, rouge/orange = alerte active.
        """
        for person in persons:
            bbox  = person.bbox
            alert = active_alerts.get(person.track_id)

            # Couleur selon l'état de la personne
            color = ALERT_COLORS.get(alert, Colors.GREEN) if alert else Colors.GREEN

            # ── Bounding box ──────────────────────────────────────
            cv2.rectangle(
                frame,
                (bbox.x1, bbox.y1), (bbox.x2, bbox.y2),
                color, thickness=2
            )

            # ── Label ID et confiance ─────────────────────────────
            label = f"#{person.track_id}"
            if alert:
                label += f" {ALERT_LABELS.get(alert, alert.upper())}"

            # Fond du label pour la lisibilité
            (text_w, text_h), _ = cv2.getTextSize(
                label, self._font, self._font_scale, self._thickness
            )
            cv2.rectangle(
                frame,
                (bbox.x1, bbox.y1 - text_h - 8),
                (bbox.x1 + text_w + 4, bbox.y1),
                color, thickness=-1  # Rempli
            )
            cv2.putText(
                frame, label,
                (bbox.x1 + 2, bbox.y1 - 4),
                self._font, self._font_scale,
                Colors.WHITE if alert else Colors.BLACK,
                self._thickness, cv2.LINE_AA
            )

            # ── Indicateur de confiance (barre en bas du bbox) ────
            bar_w   = int(bbox.width * person.confidence)
            bar_y   = bbox.y2 + 3
            cv2.rectangle(
                frame,
                (bbox.x1, bar_y),
                (bbox.x1 + bbox.width, bar_y + 3),
                Colors.GRAY, thickness=-1
            )
            cv2.rectangle(
                frame,
                (bbox.x1, bar_y),
                (bbox.x1 + bar_w, bar_y + 3),
                color, thickness=-1
            )

    def _draw_zones(
        self,
        frame: np.ndarray,
        zones: list[ZoneDefinition],
    ) -> None:
        """
        Dessine les polygones des zones interdites.
        Contour coloré + remplissage semi-transparent.
        """
        frame_h, frame_w = frame.shape[:2]

        for zone in zones:
            if not zone.active or len(zone.polygon) < 3:
                continue

            # Convertir les coordonnées normalisées en pixels
            pts = np.array([
                [int(x * frame_w), int(y * frame_h)]
                for x, y in zone.polygon
            ], dtype=np.int32)

            # Couleur depuis la définition de la zone (hex → BGR)
            color = self._hex_to_bgr(zone.color)

            # Remplissage semi-transparent
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)

            # Contour
            cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

            # Label de la zone
            if len(pts) > 0:
                center_x = int(pts[:, 0].mean())
                center_y = int(pts[:, 1].mean())
                cv2.putText(
                    frame, zone.name,
                    (center_x - 40, center_y),
                    self._font, 0.5, color, 1, cv2.LINE_AA
                )

    def _draw_status_bar(
        self,
        frame: np.ndarray,
        person_count: int,
        fps: float,
    ) -> None:
        """
        Barre de statut en bas de l'image : FPS + nombre de personnes.
        """
        frame_h, frame_w = frame.shape[:2]
        bar_h = 24

        # Fond semi-transparent
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, frame_h - bar_h), (frame_w, frame_h), Colors.BLACK, -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # FPS
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            frame, fps_text,
            (8, frame_h - 7),
            self._font, 0.45, Colors.GREEN, 1, cv2.LINE_AA
        )

        # Nombre de personnes
        persons_text = f"Personnes: {person_count}"
        cv2.putText(
            frame, persons_text,
            (frame_w - 120, frame_h - 7),
            self._font, 0.45, Colors.WHITE, 1, cv2.LINE_AA
        )

    @staticmethod
    def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
        """
        Convertit une couleur hex (#RRGGBB) en BGR pour OpenCV.
        Retourne bleu par défaut si format invalide.
        """
        try:
            h = hex_color.lstrip("#")
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            return (b, g, r)   # OpenCV = BGR
        except (ValueError, IndexError):
            return Colors.BLUE

    def draw_alert_banner(
        self,
        frame: np.ndarray,
        event_type: str,
        confidence: float,
    ) -> None:
        """
        Bannière d'alerte en haut de la frame.
        Appelée immédiatement quand un événement est détecté.
        """
        color = ALERT_COLORS.get(event_type, Colors.RED)
        label = ALERT_LABELS.get(event_type, event_type.upper())
        text  = f"⚠ ALERTE : {label}  ({confidence:.0%})"

        frame_w = frame.shape[1]

        # Fond coloré
        cv2.rectangle(frame, (0, 0), (frame_w, 32), color, thickness=-1)

        # Texte
        cv2.putText(
            frame, text,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            Colors.WHITE, 2, cv2.LINE_AA
        )