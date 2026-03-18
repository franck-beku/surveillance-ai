# ──────────────────────────────────────────────────────────────────────────────
# detectors/yolo_detector.py
#
# Détection des personnes et objets avec YOLOv8 (Ultralytics).
# Suivi des individus avec un tracker IoU maison (remplacement DeepSORT).
#
# Note : DeepSORT incompatible Python 3.13 (pkg_resources supprimé).
# Le tracker IoU assigne des IDs persistants par chevauchement de bounding boxes.
# UC2, UC5, UC6, UC8 fonctionnent normalement.
# UC3, UC10 (trajectoires longues) moins précis mais fonctionnels.
# ──────────────────────────────────────────────────────────────────────────────

from dataclasses import dataclass
from typing import Optional
import numpy as np
from loguru import logger

from config.settings import thresholds


@dataclass
class BoundingBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height if self.height > 0 else 0.0

    def to_normalized(self, frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
        return (self.x1 / frame_w, self.y1 / frame_h,
                self.x2 / frame_w, self.y2 / frame_h)

    def iou(self, other: "BoundingBox") -> float:
        """Intersection over Union avec un autre bbox."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


@dataclass
class TrackedPerson:
    track_id: int
    bbox: BoundingBox
    confidence: float
    frame_count: int = 0

    @property
    def bbox_ratio(self) -> float:
        return self.bbox.aspect_ratio

    def center_normalized(self, frame_w: int, frame_h: int) -> tuple[float, float]:
        return self.bbox.center_x / frame_w, self.bbox.center_y / frame_h


@dataclass
class TrackedObject:
    track_id: int
    bbox: BoundingBox
    confidence: float
    class_name: str
    static_frames: int = 0
    owner_id: Optional[int] = None


class SimpleIoUTracker:
    """
    Tracker léger basé sur l'IoU — remplace DeepSORT (incompatible Python 3.13).
    Associe chaque détection au track existant avec l'IoU le plus élevé.
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30):
        self._iou_threshold = iou_threshold
        self._max_age       = max_age
        self._tracks: dict[int, dict] = {}
        self._next_id = 1

    def update(self, detections: list[tuple]) -> list[TrackedPerson]:
        # Vieillir tous les tracks
        for track in self._tracks.values():
            track["age"] += 1

        matched_ids = set()
        result      = []

        for bbox, conf in detections:
            best_id  = None
            best_iou = self._iou_threshold

            for track_id, track in self._tracks.items():
                if track_id in matched_ids:
                    continue
                iou = bbox.iou(track["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_id  = track_id

            if best_id is not None:
                self._tracks[best_id].update({"bbox": bbox, "age": 0})
                self._tracks[best_id]["frame_count"] += 1
                matched_ids.add(best_id)
                result.append(TrackedPerson(
                    track_id=best_id, bbox=bbox, confidence=conf,
                    frame_count=self._tracks[best_id]["frame_count"],
                ))
            else:
                nid = self._next_id
                self._next_id += 1
                self._tracks[nid] = {"bbox": bbox, "age": 0, "frame_count": 1}
                result.append(TrackedPerson(track_id=nid, bbox=bbox, confidence=conf))

        # Supprimer les tracks trop vieux
        self._tracks = {k: v for k, v in self._tracks.items() if v["age"] <= self._max_age}
        return result


class YOLODetector:
    """YOLOv8 + tracker IoU maison (compatible Python 3.13)."""

    PERSON_CLASS_ID  = 0
    OBJECT_CLASS_IDS = {24: "backpack", 26: "handbag", 28: "suitcase"}

    def __init__(self):
        self._model   = None
        self._tracker = None
        self._loaded  = False
        self._conf_threshold = thresholds.get("yolo", "confidence_threshold", 0.5)
        self._iou_threshold  = thresholds.get("yolo", "iou_threshold", 0.45)
        self._model_name     = thresholds.get("yolo", "model", "yolov8n.pt")

    def load(self) -> None:
        try:
            from ultralytics import YOLO
            logger.info(f"Chargement YOLOv8 ({self._model_name})...")
            self._model   = YOLO(self._model_name)
            self._tracker = SimpleIoUTracker(iou_threshold=0.3, max_age=30)
            self._loaded  = True
            logger.success("YOLOv8 + tracker IoU chargés")
        except ImportError as e:
            logger.error(f"Dépendance manquante : {e}")
            raise
        except Exception as e:
            logger.error(f"Erreur chargement modèle : {e}")
            raise

    def detect(self, frame: np.ndarray) -> tuple[list[TrackedPerson], list[TrackedObject]]:
        if not self._loaded:
            return [], []

        frame_h, frame_w = frame.shape[:2]

        results = self._model(
            frame,
            conf=self._conf_threshold,
            iou=self._iou_threshold,
            verbose=False,
            classes=list(self.OBJECT_CLASS_IDS.keys()) + [self.PERSON_CLASS_ID],
        )[0]

        person_detections = []
        tracked_objects   = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(frame_w, x2); y2 = min(frame_h, y2)
            bbox = BoundingBox(x1, y1, x2, y2)

            if cls_id == self.PERSON_CLASS_ID:
                person_detections.append((bbox, conf))
            elif cls_id in self.OBJECT_CLASS_IDS:
                tracked_objects.append(TrackedObject(
                    track_id=-1, bbox=bbox, confidence=conf,
                    class_name=self.OBJECT_CLASS_IDS[cls_id],
                ))

        tracked_persons = self._tracker.update(person_detections) if person_detections else []
        return tracked_persons, tracked_objects

    def unload(self) -> None:
        self._model   = None
        self._tracker = None
        self._loaded  = False
        logger.info("YOLODetector déchargé")

    @property
    def is_loaded(self) -> bool:
        return self._loaded