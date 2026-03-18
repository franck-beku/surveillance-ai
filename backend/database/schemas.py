# ──────────────────────────────────────────────────────────────────────────────
# database/schemas.py
#
# Schémas Pydantic pour la validation des données entrantes et sortantes.
# Séparés des modèles SQLAlchemy pour respecter le principe de séparation
# des responsabilités (ORM ≠ API).
#
# Conventions de nommage :
#   - XxxBase    : champs communs
#   - XxxCreate  : données pour la création (POST)
#   - XxxUpdate  : données pour la mise à jour (PATCH)
#   - XxxRead    : données retournées par l'API (GET)
# ──────────────────────────────────────────────────────────────────────────────

from datetime import datetime
from typing import Optional, Any
from pydantic import BaseModel, Field, ConfigDict

from database.models import EventTypeEnum, SeverityEnum, AlertStatusEnum


# ─── Schémas Zone ─────────────────────────────────────────────

class ZoneBase(BaseModel):
    name: str = Field(..., min_length=1, max_length=100, description="Nom de la zone")
    # Polygone en coordonnées normalisées [[x, y], ...]
    polygon: list[list[float]] = Field(..., min_length=3, description="Minimum 3 points")
    color: str = Field(default="#ef4444", description="Couleur hex d'affichage")
    active: bool = Field(default=True)


class ZoneCreate(ZoneBase):
    pass


class ZoneUpdate(BaseModel):
    name: Optional[str]    = None
    polygon: Optional[list[list[float]]] = None
    color: Optional[str]   = None
    active: Optional[bool] = None


class ZoneRead(ZoneBase):
    id: str
    camera_id: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ─── Schémas Camera ───────────────────────────────────────────

class CameraBase(BaseModel):
    name: str     = Field(..., min_length=1, max_length=100)
    # Source : 0 (webcam), rtsp://... (IP), /chemin/video.mp4 (fichier)
    source: str   = Field(..., description="Index webcam, URL RTSP ou chemin fichier")
    location: Optional[str] = Field(None, max_length=200)
    fps: int      = Field(default=10, ge=1, le=60)
    resolution: Optional[list[int]] = Field(default=[640, 480])


class CameraCreate(CameraBase):
    pass


class CameraUpdate(BaseModel):
    name: Optional[str]       = None
    source: Optional[str]     = None
    location: Optional[str]   = None
    active: Optional[bool]    = None
    fps: Optional[int]        = Field(None, ge=1, le=60)
    resolution: Optional[list[int]] = None


class CameraRead(CameraBase):
    id: str
    active: bool
    created_at: datetime
    zones: list[ZoneRead] = []

    model_config = ConfigDict(from_attributes=True)


# ─── Schémas Alert ────────────────────────────────────────────

class AlertBase(BaseModel):
    event_type: EventTypeEnum
    severity: SeverityEnum    = SeverityEnum.MEDIUM
    camera_id: Optional[str]  = None
    camera_name: Optional[str] = None
    confidence: float         = Field(default=0.0, ge=0.0, le=1.0)
    person_ids: list[int]     = []
    image_path: Optional[str] = None
    video_path: Optional[str] = None
    metadata: Optional[dict[str, Any]] = {}


class AlertCreate(AlertBase):
    pass


class AlertUpdate(BaseModel):
    """Seuls le statut peut être modifié par l'opérateur."""
    status: Optional[AlertStatusEnum] = None


class AlertRead(AlertBase):
    id: str
    status: AlertStatusEnum
    timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


# ─── Schémas utilitaires ──────────────────────────────────────

class DashboardStats(BaseModel):
    """Statistiques affichées dans la barre de statut du dashboard."""
    total_alerts_today: int  = 0
    active_cameras: int      = 0
    critical_alerts: int     = 0
    last_alert_at: Optional[datetime] = None


class WSMessage(BaseModel):
    """Format des messages envoyés via WebSocket."""
    type: str                           # "alert", "ping", "camera_status"
    payload: Optional[Any] = None


class CameraStatus(BaseModel):
    """Statut temps réel d'une caméra envoyé via WebSocket."""
    camera_id: str
    active: bool
    fps: float
    frame_count: int