# ──────────────────────────────────────────────────────────────────────────────
# api/websocket.py
#
# Endpoint WebSocket pour la diffusion des alertes en temps réel.
#
# Architecture :
#   - Un ConnectionManager gère tous les clients connectés
#   - Quand une alerte est créée par AlertManager → broadcast à tous les clients
#   - Le frontend React écoute via le hook useWebSocket
#
# Endpoint :
#   WS /ws/alerts → connexion WebSocket pour recevoir les alertes JSON
#
# Format des messages envoyés :
#   { "type": "alert",  "payload": { ...alert_data } }
#   { "type": "ping",   "payload": null }
#   { "type": "camera_status", "payload": { ...status } }
# ──────────────────────────────────────────────────────────────────────────────

import asyncio
import json
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from loguru import logger

router = APIRouter(tags=["websocket"])


class ConnectionManager:
    """
    Gère les connexions WebSocket actives.

    Thread-safety : les méthodes connect/disconnect/broadcast sont
    appelées depuis des coroutines async — pas besoin de lock.
    """

    def __init__(self):
        # Liste des connexions WebSocket actives
        self._connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket) -> None:
        """Accepte et enregistre une nouvelle connexion."""
        await websocket.accept()
        self._connections.append(websocket)
        logger.info(f"WebSocket connecté — {len(self._connections)} client(s) actif(s)")

    def disconnect(self, websocket: WebSocket) -> None:
        """Retire une connexion de la liste."""
        if websocket in self._connections:
            self._connections.remove(websocket)
        logger.info(f"WebSocket déconnecté — {len(self._connections)} client(s) restant(s)")

    async def broadcast(self, message: dict) -> None:
        """
        Envoie un message JSON à tous les clients connectés.
        Retire automatiquement les connexions mortes.
        """
        if not self._connections:
            return

        dead_connections = []
        message_str = json.dumps(message, default=str)  # default=str pour les datetime

        for websocket in self._connections:
            try:
                await websocket.send_text(message_str)
            except Exception:
                # Connexion morte → à supprimer
                dead_connections.append(websocket)

        # Nettoyer les connexions mortes
        for ws in dead_connections:
            self.disconnect(ws)

    async def send_to(self, websocket: WebSocket, message: dict) -> None:
        """Envoie un message à un seul client (utilisé pour le ping)."""
        try:
            await websocket.send_text(json.dumps(message, default=str))
        except Exception:
            self.disconnect(websocket)

    @property
    def connection_count(self) -> int:
        return len(self._connections)


# ─── Instance globale du ConnectionManager ────────────────────
# Partagée entre le endpoint WebSocket et AlertManager
ws_manager = ConnectionManager()


async def broadcast_alert(alert_data: dict) -> None:
    """
    Fonction de broadcast exposée à AlertManager.
    Signature : async def broadcast_alert(alert_dict: dict)

    Encapsule le format du message WebSocket pour découpler
    AlertManager de l'implémentation WebSocket.
    """
    message = {
        "type":    "alert",
        "payload": alert_data,
    }
    await ws_manager.broadcast(message)


@router.websocket("/ws/alerts")
async def websocket_alerts(websocket: WebSocket):
    """
    Endpoint WebSocket principal.

    Cycle de vie :
      1. Client se connecte → accepté par ConnectionManager
      2. Ping toutes les 30s pour maintenir la connexion ouverte
      3. AlertManager appelle broadcast_alert() → message envoyé à tous
      4. Client se déconnecte → retiré proprement de la liste

    Le client peut aussi envoyer des messages (non traités pour l'instant,
    prévus pour les acquittements temps réel dans une future version).
    """
    await ws_manager.connect(websocket)

    try:
        # Message de bienvenue
        await ws_manager.send_to(websocket, {
            "type":    "ping",
            "payload": {"message": "Connecté au système de surveillance"},
        })

        # Boucle principale : maintenir la connexion avec des pings
        while True:
            try:
                # Attendre un message du client (timeout 30s)
                # Si le client ne répond pas → WebSocketDisconnect
                await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=30.0,
                )
            except asyncio.TimeoutError:
                # Envoyer un ping pour vérifier que le client est toujours là
                await ws_manager.send_to(websocket, {
                    "type":    "ping",
                    "payload": None,
                })

    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"Erreur WebSocket : {e}")
        ws_manager.disconnect(websocket)