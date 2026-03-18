# ──────────────────────────────────────────────────────────────────────────────
# database/crud.py
#
# Fonctions CRUD (Create, Read, Update, Delete) pour toutes les entités.
# Ces fonctions sont appelées depuis les routes FastAPI et isolent
# complètement la logique base de données du code métier.
#
# Note importante : toutes les requêtes Camera utilisent selectinload(Camera.zones)
# pour charger les zones explicitement en mode async.
# Sans ça, SQLAlchemy tente un lazy load → MissingGreenlet error.
# ──────────────────────────────────────────────────────────────────────────────

from datetime import datetime, timedelta
from typing import Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete, func, desc
from sqlalchemy.orm import selectinload   # Chargement explicite des relations
from loguru import logger

from database.models import Alert, Camera, Zone, AlertStatusEnum, EventTypeEnum, SeverityEnum
from database.schemas import (
    AlertCreate, AlertUpdate,
    CameraCreate, CameraUpdate,
    ZoneCreate, ZoneUpdate,
    DashboardStats,
)


# ══════════════════════════════════════════════════════════════
# CRUD — Camera
# ══════════════════════════════════════════════════════════════

async def get_cameras(db: AsyncSession) -> list[Camera]:
    """
    Retourne toutes les caméras avec leurs zones associées.
    selectinload évite le lazy loading interdit en mode async.
    """
    result = await db.execute(
        select(Camera)
        .options(selectinload(Camera.zones))  # Charge les zones explicitement
        .order_by(Camera.created_at)
    )
    return list(result.scalars().all())


async def get_camera(db: AsyncSession, camera_id: str) -> Optional[Camera]:
    """
    Retourne une caméra par son ID avec ses zones chargées.
    Retourne None si introuvable.
    """
    result = await db.execute(
        select(Camera)
        .options(selectinload(Camera.zones))  # Charge les zones explicitement
        .where(Camera.id == camera_id)
    )
    return result.scalar_one_or_none()


async def create_camera(db: AsyncSession, data: CameraCreate) -> Camera:
    """
    Crée une nouvelle caméra en base.
    Recharge l'objet avec selectinload après le flush pour éviter MissingGreenlet
    lors de la sérialisation des zones par FastAPI.
    """
    camera = Camera(**data.model_dump())
    db.add(camera)
    await db.flush()  # Génère l'ID sans commit définitif

    # Recharger avec les zones pour éviter l'erreur MissingGreenlet
    result = await db.execute(
        select(Camera)
        .options(selectinload(Camera.zones))
        .where(Camera.id == camera.id)
    )
    camera = result.scalar_one()
    logger.info(f"Caméra créée : {camera.name} (id={camera.id})")
    return camera


async def update_camera(db: AsyncSession, camera_id: str, data: CameraUpdate) -> Optional[Camera]:
    """
    Met à jour une caméra existante. Retourne None si introuvable.
    Recharge avec selectinload après le flush.
    """
    camera = await get_camera(db, camera_id)
    if not camera:
        return None

    # Mise à jour uniquement des champs fournis (partial update)
    for field, value in data.model_dump(exclude_none=True).items():
        setattr(camera, field, value)
    await db.flush()

    # Recharger avec les zones après modification
    result = await db.execute(
        select(Camera)
        .options(selectinload(Camera.zones))
        .where(Camera.id == camera_id)
    )
    return result.scalar_one()


async def delete_camera(db: AsyncSession, camera_id: str) -> bool:
    """Supprime une caméra et ses zones (cascade). Retourne True si supprimé."""
    result = await db.execute(delete(Camera).where(Camera.id == camera_id))
    return result.rowcount > 0


# ══════════════════════════════════════════════════════════════
# CRUD — Zone
# ══════════════════════════════════════════════════════════════

async def get_zones(db: AsyncSession, camera_id: str) -> list[Zone]:
    """Retourne toutes les zones d'une caméra."""
    result = await db.execute(
        select(Zone)
        .where(Zone.camera_id == camera_id)
        .order_by(Zone.created_at)
    )
    return list(result.scalars().all())


async def get_zone(db: AsyncSession, zone_id: str) -> Optional[Zone]:
    """Retourne une zone par son ID."""
    result = await db.execute(select(Zone).where(Zone.id == zone_id))
    return result.scalar_one_or_none()


async def create_zone(db: AsyncSession, camera_id: str, data: ZoneCreate) -> Zone:
    """Crée une nouvelle zone interdite pour une caméra."""
    zone = Zone(camera_id=camera_id, **data.model_dump())
    db.add(zone)
    await db.flush()
    await db.refresh(zone)
    logger.info(f"Zone créée : {zone.name} sur caméra {camera_id}")
    return zone


async def update_zone(db: AsyncSession, zone_id: str, data: ZoneUpdate) -> Optional[Zone]:
    """Met à jour une zone existante."""
    zone = await get_zone(db, zone_id)
    if not zone:
        return None
    for field, value in data.model_dump(exclude_none=True).items():
        setattr(zone, field, value)
    await db.flush()
    await db.refresh(zone)
    return zone


async def delete_zone(db: AsyncSession, zone_id: str) -> bool:
    """Supprime une zone interdite."""
    result = await db.execute(delete(Zone).where(Zone.id == zone_id))
    return result.rowcount > 0


# ══════════════════════════════════════════════════════════════
# CRUD — Alert
# ══════════════════════════════════════════════════════════════

async def get_alerts(
    db: AsyncSession,
    event_type: Optional[str] = None,
    camera_id: Optional[str]  = None,
    severity: Optional[str]   = None,
    status: Optional[str]     = None,
    limit: int  = 100,
    offset: int = 0,
) -> list[Alert]:
    """
    Retourne les alertes avec filtres optionnels.
    Triées par date décroissante (les plus récentes en premier).
    """
    query = select(Alert).order_by(desc(Alert.timestamp))

    # Application des filtres si fournis
    if event_type:
        query = query.where(Alert.event_type == event_type)
    if camera_id:
        query = query.where(Alert.camera_id == camera_id)
    if severity:
        query = query.where(Alert.severity == severity)
    if status:
        query = query.where(Alert.status == status)

    # Pagination
    query = query.limit(limit).offset(offset)

    result = await db.execute(query)
    return list(result.scalars().all())


async def get_alert(db: AsyncSession, alert_id: str) -> Optional[Alert]:
    """Retourne une alerte par son ID."""
    result = await db.execute(select(Alert).where(Alert.id == alert_id))
    return result.scalar_one_or_none()


async def create_alert(db: AsyncSession, data: AlertCreate) -> Alert:
    """
    Crée une nouvelle alerte en base.
    Appelé par AlertManager quand un événement est détecté.
    """
    alert = Alert(**data.model_dump())
    db.add(alert)
    await db.flush()
    await db.refresh(alert)
    logger.info(
        f"Alerte créée : {alert.event_type.value} "
        f"(sévérité={alert.severity.value}, caméra={alert.camera_name})"
    )
    return alert


async def update_alert(db: AsyncSession, alert_id: str, data: AlertUpdate) -> Optional[Alert]:
    """Met à jour le statut d'une alerte (acquittement, faux positif...)."""
    alert = await get_alert(db, alert_id)
    if not alert:
        return None
    for field, value in data.model_dump(exclude_none=True).items():
        setattr(alert, field, value)
    await db.flush()
    await db.refresh(alert)
    return alert


async def delete_alert(db: AsyncSession, alert_id: str) -> bool:
    """Supprime une alerte de la base de données."""
    result = await db.execute(delete(Alert).where(Alert.id == alert_id))
    return result.rowcount > 0


async def get_dashboard_stats(db: AsyncSession) -> DashboardStats:
    """
    Calcule les statistiques pour la barre de statut du dashboard.
    Requête optimisée avec agrégations SQL.
    """
    today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)

    # Total alertes aujourd'hui
    total_today = await db.scalar(
        select(func.count(Alert.id))
        .where(Alert.timestamp >= today_start)
    )

    # Alertes critiques non résolues
    critical = await db.scalar(
        select(func.count(Alert.id))
        .where(Alert.severity == SeverityEnum.CRITICAL)
        .where(Alert.status == AlertStatusEnum.NEW)
    )

    # Caméras actives
    active_cams = await db.scalar(
        select(func.count(Camera.id)).where(Camera.active == True)
    )

    # Dernière alerte
    last_alert = await db.scalar(
        select(func.max(Alert.timestamp))
    )

    return DashboardStats(
        total_alerts_today=total_today or 0,
        active_cameras=active_cams or 0,
        critical_alerts=critical or 0,
        last_alert_at=last_alert,
    )


async def delete_old_alerts(db: AsyncSession, retention_days: int) -> int:
    """
    Supprime les alertes plus anciennes que retention_days jours.
    Appelé périodiquement pour respecter le RGPD / Loi 25.
    Retourne le nombre d'alertes supprimées.
    """
    cutoff = datetime.utcnow() - timedelta(days=retention_days)
    result = await db.execute(
        delete(Alert).where(Alert.timestamp < cutoff)
    )
    count = result.rowcount
    if count > 0:
        logger.info(f"RGPD : {count} alerte(s) supprimée(s) (rétention {retention_days}j)")
    return count