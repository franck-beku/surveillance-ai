// ──────────────────────────────────────────────────────────────────────────────
// services/api.ts
//
// Service centralisé pour tous les appels HTTP vers le backend FastAPI.
// Utilise axios avec un baseURL /api proxifié par Vite vers localhost:8000.
//
// Note importante : toutes les routes ont un slash final (ex: /cameras/)
// car FastAPI enregistre les routes avec slash et redirige sans slash → 307.
// ──────────────────────────────────────────────────────────────────────────────

import axios from 'axios'
import type { Alert, AlertFilters, Camera, Zone, DashboardStats } from '@/types'

// ─── Instance axios partagée ──────────────────────────────────
// baseURL '/api' est proxifié par Vite vers http://localhost:8000/api
const api = axios.create({
  baseURL: '/api',
  timeout: 10_000,
  headers: { 'Content-Type': 'application/json' },
})

// ─── Alertes ──────────────────────────────────────────────────
export const alertsApi = {

  // Liste toutes les alertes avec filtres optionnels
  getAll: (filters?: AlertFilters) =>
    api.get<Alert[]>('/alerts/', { params: filters }).then(r => r.data),

  // Détail d'une alerte par son ID
  getById: (id: string) =>
    api.get<Alert>(`/alerts/${id}`).then(r => r.data),

  // Acquitter une alerte (opérateur l'a vue)
  acknowledge: (id: string) =>
    api.patch<Alert>(`/alerts/${id}`, { status: 'acknowledged' }).then(r => r.data),

  // Marquer comme faux positif
  markFalsePositive: (id: string) =>
    api.patch<Alert>(`/alerts/${id}`, { status: 'false_positive' }).then(r => r.data),

  // Supprimer une alerte
  delete: (id: string) =>
    api.delete(`/alerts/${id}`).then(r => r.data),

  // Statistiques pour la barre de statut du dashboard
  getStats: () =>
    api.get<DashboardStats>('/alerts/stats').then(r => r.data),
}

// ─── Caméras ──────────────────────────────────────────────────
export const camerasApi = {

  // Liste toutes les caméras configurées
  getAll: () =>
    api.get<Camera[]>('/cameras/').then(r => r.data),

  // Détail d'une caméra avec ses zones
  getById: (id: string) =>
    api.get<Camera>(`/cameras/${id}`).then(r => r.data),

  // Ajouter une nouvelle caméra (ne la démarre pas)
  create: (data: Omit<Camera, 'id' | 'zones'>) =>
    api.post<Camera>('/cameras/', data).then(r => r.data),

  // Modifier les paramètres d'une caméra
  update: (id: string, data: Partial<Camera>) =>
    api.patch<Camera>(`/cameras/${id}`, data).then(r => r.data),

  // Supprimer une caméra et ses zones
  delete: (id: string) =>
    api.delete(`/cameras/${id}`).then(r => r.data),

  // Démarrer l'analyse vidéo dans un thread dédié
  start: (id: string) =>
    api.post(`/cameras/${id}/start`).then(r => r.data),

  // Arrêter proprement le thread d'analyse
  stop: (id: string) =>
    api.post(`/cameras/${id}/stop`).then(r => r.data),
}

// ─── Zones interdites ─────────────────────────────────────────
export const zonesApi = {

  // Liste les zones d'une caméra
  getByCameraId: (cameraId: string) =>
    api.get<Zone[]>(`/cameras/${cameraId}/zones`).then(r => r.data),

  // Créer une zone interdite (polygone normalisé)
  create: (cameraId: string, data: Omit<Zone, 'id' | 'camera_id'>) =>
    api.post<Zone>(`/cameras/${cameraId}/zones`, data).then(r => r.data),

  // Modifier une zone (polygone, nom, couleur, activation)
  update: (cameraId: string, zoneId: string, data: Partial<Zone>) =>
    api.patch<Zone>(`/cameras/${cameraId}/zones/${zoneId}`, data).then(r => r.data),

  // Supprimer une zone
  delete: (cameraId: string, zoneId: string) =>
    api.delete(`/cameras/${cameraId}/zones/${zoneId}`).then(r => r.data),
}

// ─── URLs médias ──────────────────────────────────────────────
// Utilisées par AlertCard pour afficher les captures et clips vidéo
export const mediaUrl = {
  // URL du flux MJPEG d'une caméra — utilisé dans <img src={...} />
  stream: (cameraId: string) => `/video_feed/${cameraId}`,
  // URL d'une capture image d'alerte
  image:  (path: string)     => `/api/media/images/${path}`,
  // URL d'un clip vidéo d'alerte
  video:  (path: string)     => `/api/media/videos/${path}`,
}

export default api