# ──────────────────────────────────────────────────────────────────────────────
# api/alerts.py
#
# Routes FastAPI pour la gestion des alertes.
#
# Endpoints :
#   GET    /alerts          → liste les alertes (avec filtres)
#   GET    /alerts/stats    → statistiques dashboard
#   GET    /alerts/{id}     → détail d'une alerte
#   PATCH  /alerts/{id}     → modifier le statut (acquitter, faux positif)
#   DELETE /alerts/{id}     → supprimer une alerte
# ──────────────────────────────────────────────────────────────────────────────

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.connection import get_db
from database.schemas import AlertRead, AlertUpdate, DashboardStats
from database import crud

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("/stats", response_model=DashboardStats)
async def get_stats(db: AsyncSession = Depends(get_db)):
    """
    Retourne les statistiques pour la barre de statut du dashboard.
    Requête optimisée avec agrégations SQL.
    """
    return await crud.get_dashboard_stats(db)


@router.get("/", response_model=list[AlertRead])
async def list_alerts(
    # Filtres optionnels via query parameters
    event_type: Optional[str] = Query(None, description="Type d'événement"),
    camera_id:  Optional[str] = Query(None, description="ID de la caméra"),
    severity:   Optional[str] = Query(None, description="Niveau de sévérité"),
    status:     Optional[str] = Query(None, description="Statut de traitement"),
    limit:      int           = Query(100, ge=1, le=500, description="Nombre max de résultats"),
    offset:     int           = Query(0,   ge=0,         description="Décalage pour la pagination"),
    db: AsyncSession = Depends(get_db),
):
    """
    Retourne les alertes avec filtres optionnels.
    Triées par date décroissante (les plus récentes en premier).
    """
    return await crud.get_alerts(
        db,
        event_type=event_type,
        camera_id=camera_id,
        severity=severity,
        status=status,
        limit=limit,
        offset=offset,
    )


@router.get("/{alert_id}", response_model=AlertRead)
async def get_alert(alert_id: str, db: AsyncSession = Depends(get_db)):
    """Retourne le détail complet d'une alerte."""
    alert = await crud.get_alert(db, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail="Alerte introuvable")
    return alert


@router.patch("/{alert_id}", response_model=AlertRead)
async def update_alert(
    alert_id: str,
    data: AlertUpdate,
    db: AsyncSession = Depends(get_db),
):
    """
    Met à jour le statut d'une alerte.
    Utilisé pour acquitter, marquer comme faux positif ou résoudre.
    """
    alert = await crud.update_alert(db, alert_id, data)
    if not alert:
        raise HTTPException(status_code=404, detail="Alerte introuvable")
    return alert


@router.delete("/{alert_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_alert(alert_id: str, db: AsyncSession = Depends(get_db)):
    """Supprime une alerte de la base de données."""
    deleted = await crud.delete_alert(db, alert_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Alerte introuvable")