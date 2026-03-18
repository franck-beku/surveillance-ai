// ─── Types d'événements ────────────────────────────────────────
export type EventType =
  | 'fall'        // UC2 — chute
  | 'loitering'   // UC3 — errance
  | 'crowd'       // UC4 — attroupement
  | 'abandoned'   // UC5 — bagage abandonné
  | 'child_alone' // UC6 — enfant seul
  | 'fight'       // UC7 — bagarre
  | 'intrusion'   // UC8 — zone interdite
  | 'panic'       // UC9 — panique
  | 'following'   // UC10 — filature

export type AlertSeverity = 'critical' | 'high' | 'medium' | 'low'

export type AlertStatus = 'new' | 'acknowledged' | 'resolved' | 'false_positive'

// ─── Alerte ────────────────────────────────────────────────────
export interface Alert {
  id: string
  event_type: EventType
  severity: AlertSeverity
  status: AlertStatus
  camera_id: string
  camera_name: string
  timestamp: string           // ISO 8601
  confidence: number          // 0.0 – 1.0
  person_ids: number[]        // IDs DeepSORT impliqués
  image_path?: string         // capture PNG
  video_path?: string         // clip MP4 5–10s
  metadata?: Record<string, unknown>
}

// ─── Caméra ────────────────────────────────────────────────────
export interface Camera {
  id: string
  name: string
  source: string              // 0 = webcam, URL = IP cam, chemin = fichier
  location: string
  active: boolean
  fps: number
  resolution: [number, number]
  zones: Zone[]
}

// ─── Zone interdite ────────────────────────────────────────────
export interface Zone {
  id: string
  camera_id: string
  name: string
  polygon: [number, number][] // coordonnées normalisées 0.0–1.0
  active: boolean
  color: string
}

// ─── WebSocket messages ────────────────────────────────────────
export interface WSMessage {
  type: 'alert' | 'ping' | 'camera_status'
  payload: Alert | CameraStatus | null
}

export interface CameraStatus {
  camera_id: string
  active: boolean
  fps: number
  frame_count: number
}

// ─── Stats dashboard ───────────────────────────────────────────
export interface DashboardStats {
  total_alerts_today: number
  active_cameras: number
  critical_alerts: number
  last_alert_at: string | null
}

// ─── Filtres alertes ───────────────────────────────────────────
export interface AlertFilters {
  event_type?: EventType
  camera_id?: string
  severity?: AlertSeverity
  status?: AlertStatus
  from?: string
  to?: string
}

// ─── Helpers ───────────────────────────────────────────────────
export const EVENT_LABELS: Record<EventType, string> = {
  fall:        'Chute',
  loitering:   'Errance',
  crowd:       'Attroupement',
  abandoned:   'Bagage abandonné',
  child_alone: 'Enfant seul',
  fight:       'Bagarre',
  intrusion:   'Intrusion',
  panic:       'Panique',
  following:   'Filature',
}

export const EVENT_COLORS: Record<EventType, string> = {
  fall:        '#ef4444',
  fight:       '#f97316',
  panic:       '#ef4444',
  intrusion:   '#a855f7',
  child_alone: '#ec4899',
  following:   '#f97316',
  loitering:   '#eab308',
  crowd:       '#eab308',
  abandoned:   '#3b82f6',
}

export const SEVERITY_COLORS: Record<AlertSeverity, string> = {
  critical: '#ef4444',
  high:     '#f97316',
  medium:   '#eab308',
  low:      '#6b7280',
}