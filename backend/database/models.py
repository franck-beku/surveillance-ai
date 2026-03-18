# ──────────────────────────────────────────────────────────────────────────────
# database/models.py
#
# Modèles SQLAlchemy pour la base de données.
# Utilise SQLAlchemy 2.0 avec la syntaxe DeclarativeBase moderne.
#
# Tables :
#   - Camera  : caméras configurées dans le système
#   - Zone    : zones interdites associées aux caméras
#   - Alert   : alertes générées par le système IA
# ──────────────────────────────────────────────────────────────────────────────

import uuid
from datetime import datetime
from typing import Optional
from sqlalchemy import (
    String, Boolean, Integer, Float,
    DateTime, ForeignKey, JSON, Text, Enum as SAEnum
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
import enum


# ─── Enums ────────────────────────────────────────────────────

class EventTypeEnum(str, enum.Enum):
    """Types d'événements détectés par le système IA."""
    FALL        = "fall"         # UC2 — chute
    LOITERING   = "loitering"    # UC3 — errance
    CROWD       = "crowd"        # UC4 — attroupement
    ABANDONED   = "abandoned"    # UC5 — bagage abandonné
    CHILD_ALONE = "child_alone"  # UC6 — enfant seul
    FIGHT       = "fight"        # UC7 — bagarre
    INTRUSION   = "intrusion"    # UC8 — zone interdite
    PANIC       = "panic"        # UC9 — panique
    FOLLOWING   = "following"    # UC10 — filature


class SeverityEnum(str, enum.Enum):
    """Niveaux de criticité des alertes."""
    CRITICAL = "critical"   # Intervention immédiate requise
    HIGH     = "high"       # Attention élevée
    MEDIUM   = "medium"     # Surveillance renforcée
    LOW      = "low"        # Information


class AlertStatusEnum(str, enum.Enum):
    """Statuts de traitement des alertes."""
    NEW            = "new"            # Non traitée
    ACKNOWLEDGED   = "acknowledged"   # Vue par l'opérateur
    RESOLVED       = "resolved"       # Résolue
    FALSE_POSITIVE = "false_positive" # Faux positif confirmé


# ─── Base déclarative ─────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ─── Modèle Camera ────────────────────────────────────────────

class Camera(Base):
    """
    Représente une caméra configurée dans le système.
    La source peut être :
      - Un entier (0, 1...) pour une webcam locale
      - Une URL RTSP pour une caméra IP
      - Un chemin vers un fichier vidéo pour les tests
    """
    __tablename__ = "cameras"

    # Identifiant unique (UUID)
    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    # Nom affiché dans le dashboard
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    # Source vidéo : 0, rtsp://..., ou /chemin/video.mp4
    source: Mapped[str] = mapped_column(String(500), nullable=False)
    # Lieu physique de la caméra
    location: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    # Caméra active ou non
    active: Mapped[bool] = mapped_column(Boolean, default=False)
    # FPS de traitement (pas forcément le FPS de la caméra)
    fps: Mapped[int] = mapped_column(Integer, default=10)
    # Résolution de traitement [largeur, hauteur]
    resolution: Mapped[Optional[list]] = mapped_column(JSON, default=[640, 480])
    # Date d'ajout
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow
    )

    # Relations
    zones:  Mapped[list["Zone"]]  = relationship("Zone",  back_populates="camera", cascade="all, delete-orphan")
    alerts: Mapped[list["Alert"]] = relationship("Alert", back_populates="camera")

    def __repr__(self) -> str:
        return f"<Camera id={self.id!r} name={self.name!r} active={self.active}>"


# ─── Modèle Zone ──────────────────────────────────────────────

class Zone(Base):
    """
    Zone interdite définie sur l'image d'une caméra.
    Le polygone est stocké comme liste de points normalisés [0.0, 1.0]
    indépendamment de la résolution de la caméra.

    Exemple : [[0.1, 0.1], [0.5, 0.1], [0.5, 0.8], [0.1, 0.8]]
    """
    __tablename__ = "zones"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    # Caméra à laquelle appartient cette zone
    camera_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False
    )
    # Nom de la zone (ex: "Zone technique", "Salle serveurs")
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    # Points du polygone en coordonnées normalisées [[x, y], ...]
    polygon: Mapped[list] = mapped_column(JSON, nullable=False)
    # Couleur d'affichage dans le dashboard (hex)
    color: Mapped[str] = mapped_column(String(7), default="#ef4444")
    # Zone active ou désactivée temporairement
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Relations
    camera: Mapped["Camera"] = relationship("Camera", back_populates="zones")

    def __repr__(self) -> str:
        return f"<Zone id={self.id!r} name={self.name!r} camera={self.camera_id!r}>"


# ─── Modèle Alert ─────────────────────────────────────────────

class Alert(Base):
    """
    Alerte générée par le système IA lors de la détection d'un événement suspect.

    Chaque alerte contient :
      - Le type d'événement (chute, bagarre, intrusion...)
      - La sévérité et le statut de traitement
      - La référence à la caméra source
      - Les chemins vers la capture image et le clip vidéo
      - Les métadonnées techniques (confiance, IDs personnes, etc.)
    """
    __tablename__ = "alerts"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    # Type d'événement détecté
    event_type: Mapped[EventTypeEnum] = mapped_column(
        SAEnum(EventTypeEnum), nullable=False
    )
    # Niveau de criticité
    severity: Mapped[SeverityEnum] = mapped_column(
        SAEnum(SeverityEnum), default=SeverityEnum.MEDIUM
    )
    # Statut de traitement par l'opérateur
    status: Mapped[AlertStatusEnum] = mapped_column(
        SAEnum(AlertStatusEnum), default=AlertStatusEnum.NEW
    )
    # Caméra source de l'alerte
    camera_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("cameras.id", ondelete="SET NULL"), nullable=True
    )
    # Nom de la caméra (dénormalisé pour garder l'info si caméra supprimée)
    camera_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    # Horodatage de détection
    timestamp: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, index=True
    )
    # Score de confiance du modèle [0.0 - 1.0]
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    # IDs DeepSORT des personnes impliquées [1, 3, 7, ...]
    person_ids: Mapped[Optional[list]] = mapped_column(JSON, default=list)
    # Chemin relatif vers la capture image PNG
    image_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    # Chemin relatif vers le clip vidéo MP4 (5-10 secondes)
    video_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    # Métadonnées additionnelles (angle de chute, distance, etc.)
    # Métadonnées additionnelles — "metadata" est réservé par SQLAlchemy
    alert_metadata: Mapped[Optional[dict]] = mapped_column("alert_metadata", JSON, default=dict)

    # Relations
    camera: Mapped[Optional["Camera"]] = relationship("Camera", back_populates="alerts")

    def __repr__(self) -> str:
        return (
            f"<Alert id={self.id!r} type={self.event_type.value!r} "
            f"severity={self.severity.value!r} status={self.status.value!r}>"
        )
