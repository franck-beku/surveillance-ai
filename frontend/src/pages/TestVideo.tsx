// ──────────────────────────────────────────────────────────────────────────────
// pages/TestVideo.tsx
//
// Page de test — upload une vidéo locale et analyse avec le pipeline IA.
// Affiche la progression et les alertes détectées par UC.
// ──────────────────────────────────────────────────────────────────────────────

import { useState, useRef, useCallback, useEffect } from 'react'
import { Upload, Play, Trash2, CheckCircle, XCircle, Clock, Film, AlertTriangle, ChevronDown, ChevronUp } from 'lucide-react'
import { EVENT_LABELS, EVENT_COLORS } from '@/types'
import type { EventType } from '@/types'
import api from '@/services/api'

// ─── Types locaux ──────────────────────────────────────────────

interface TestAlert {
  event_type: EventType
  timestamp_s: number
  frame: number
  person_ids: number[]
  confidence: number
  time_label: string
}

interface JobStats {
  total_alerts: number
  by_type: Record<string, number>
  frames_analyzed: number
  analysis_time: number
  speed_factor: number
}

interface VideoInfo {
  fps: number
  width: number
  height: number
  duration: number
}

interface Job {
  id: string
  filename: string
  status: 'pending' | 'loading_models' | 'running' | 'done' | 'error'
  progress: number
  total_frames: number
  processed: number
  alerts: TestAlert[]
  stats: JobStats
  error: string | null
  created_at: number
  duration_s: number | null
  video_info?: VideoInfo
}

// UCs disponibles pour sélection
const UC_OPTIONS = [
  { id: 'uc2',  label: 'UC2 — Chute',             color: '#ef4444' },
  { id: 'uc4',  label: 'UC4 — Attroupement',       color: '#eab308' },
  { id: 'uc5',  label: 'UC5 — Bagage abandonné',   color: '#3b82f6' },
  { id: 'uc6',  label: 'UC6 — Enfant seul',        color: '#ec4899' },
  { id: 'uc8',  label: 'UC8 — Zone interdite',     color: '#a855f7' },
  { id: 'uc9',  label: 'UC9 — Panique',            color: '#ef4444' },
  { id: 'uc10', label: 'UC10 — Filature',          color: '#f97316' },
  { id: 'uc3',  label: 'UC3 — Errance (LSTM)',     color: '#eab308' },
  { id: 'uc7',  label: 'UC7 — Bagarre (LSTM)',     color: '#f97316' },
]

const STATUS_LABELS: Record<string, string> = {
  pending:        'Upload reçu — démarrage...',
  loading_models: 'Chargement des modèles IA...',
  running:        'Analyse en cours...',
  done:           '✓ Analyse terminée',
  error:          '✗ Erreur',
}

// ──────────────────────────────────────────────────────────────

export function TestVideo() {
  const [dragOver, setDragOver]       = useState(false)
  const [file, setFile]               = useState<File | null>(null)
  const [selectedUCs, setSelectedUCs] = useState<string[]>(['uc2', 'uc5', 'uc8'])
  const [job, setJob]                 = useState<Job | null>(null)
  const [uploading, setUploading]     = useState(false)
  const [expandedAlerts, setExpandedAlerts] = useState(true)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const pollRef      = useRef<ReturnType<typeof setInterval> | null>(null)

  // ── Polling progression ───────────────────────────────────
  // Interroge le backend toutes les 800ms avec un timeout de 30s
  // Le spread {...res.data} force React à détecter le changement d'état
  const startPolling = useCallback((jobId: string) => {
    if (pollRef.current) clearInterval(pollRef.current)

    pollRef.current = setInterval(async () => {
      try {
        // Timeout 30s — l'analyse peut durer ~60s, le polling doit attendre
        const res = await api.get<Job>(`/test/status/${jobId}`, { timeout: 30000 })
        console.log('Job status:', res.data.status, 'Progress:', res.data.progress)
        setJob({...res.data})  // spread pour forcer le re-render React

        if (res.data.status === 'done' || res.data.status === 'error') {
          clearInterval(pollRef.current!)
          pollRef.current = null
          console.log('Analyse terminée')
        }
      } catch (err) {
        console.error('Polling error:', err)
        clearInterval(pollRef.current!)
        pollRef.current = null
      }
    }, 800)
  }, [])

  // Nettoyage à la destruction du composant
  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current)
    }
  }, [])

  // ── Gestion du fichier ────────────────────────────────────
  const handleFile = (f: File) => {
    const allowed = ['video/mp4', 'video/avi', 'video/x-matroska', 'video/quicktime', 'video/webm']
    if (!allowed.includes(f.type) && !f.name.match(/\.(mp4|avi|mkv|mov|webm)$/i)) {
      alert('Format non supporté. Utilisez MP4, AVI, MKV, MOV ou WEBM.')
      return
    }
    setFile(f)
    setJob(null)
  }

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const f = e.dataTransfer.files[0]
    if (f) handleFile(f)
  }

  const toggleUC = (uc: string) => {
    setSelectedUCs(prev =>
      prev.includes(uc) ? prev.filter(u => u !== uc) : [...prev, uc]
    )
  }

  // ── Lancer l'analyse ──────────────────────────────────────
  const handleAnalyze = async () => {
    if (!file) return
    setUploading(true)

    try {
      const form = new FormData()
      form.append('file', file)
      form.append('enabled_ucs', selectedUCs.length > 0 ? selectedUCs.join(',') : 'all')

      const res = await api.post<{ job_id: string }>('/test/upload', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 60000,  // 60s pour l'upload
      })

      const jobId = res.data.job_id

      // Initialiser l'état du job
      setJob({
        id:           jobId,
        filename:     file.name,
        status:       'pending',
        progress:     0,
        total_frames: 0,
        processed:    0,
        alerts:       [],
        stats:        {} as JobStats,
        error:        null,
        created_at:   Date.now() / 1000,
        duration_s:   null,
      })

      // Premier poll immédiat pour récupérer l'état actuel
      try {
        const immediate = await api.get<Job>(`/test/status/${jobId}`, { timeout: 30000 })
        setJob({...immediate.data})
        console.log('Premier poll:', immediate.data.status)

        // Si déjà terminé (analyse très courte), pas besoin de polling
        if (immediate.data.status === 'done' || immediate.data.status === 'error') {
          return
        }
      } catch {
        // Ignorer l'erreur du premier poll — le polling prendra le relais
      }

      // Démarrer le polling régulier
      startPolling(jobId)

    } catch (err: any) {
      alert(`Erreur : ${err?.response?.data?.detail || err.message}`)
    } finally {
      setUploading(false)
    }
  }

  const handleReset = () => {
    setFile(null)
    setJob(null)
    if (pollRef.current) clearInterval(pollRef.current)
  }

  // ── Rendu ─────────────────────────────────────────────────
  const isRunning = job?.status === 'running'
    || job?.status === 'loading_models'
    || job?.status === 'pending'

  return (
    <div className="h-full overflow-y-auto p-6 max-w-4xl mx-auto">
      <div className="mb-6">
        <h1 className="text-lg font-semibold text-gray-100">Test vidéo</h1>
        <p className="text-sm text-gray-500 mt-1">
          Uploadez une vidéo pour tester les détecteurs sans webcam.
          Le pipeline IA analysera chaque frame et retournera les alertes détectées.
        </p>
      </div>

      {/* ── Zone d'upload ── */}
      {!job && (
        <div
          onDragOver={e => { e.preventDefault(); setDragOver(true) }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          onClick={() => !file && fileInputRef.current?.click()}
          className={`
            border-2 border-dashed rounded-xl p-8 text-center transition-all cursor-pointer mb-6
            ${dragOver
              ? 'border-indigo-500 bg-indigo-500/10'
              : file
                ? 'border-green-600/40 bg-green-600/5 cursor-default'
                : 'border-gray-700 hover:border-gray-600 bg-gray-900/50'
            }
          `}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="video/mp4,video/avi,video/x-matroska,video/quicktime,video/webm,.mp4,.avi,.mkv,.mov,.webm"
            className="hidden"
            onChange={e => e.target.files?.[0] && handleFile(e.target.files[0])}
          />

          {file ? (
            <div className="flex flex-col items-center gap-2">
              <Film size={32} className="text-green-400" />
              <p className="text-sm font-medium text-gray-200">{file.name}</p>
              <p className="text-xs text-gray-500">
                {(file.size / 1024 / 1024).toFixed(1)} Mo
              </p>
              <button
                onClick={e => { e.stopPropagation(); handleReset() }}
                className="text-xs text-red-400 hover:text-red-300 mt-1 flex items-center gap-1"
              >
                <Trash2 size={11} /> Supprimer
              </button>
            </div>
          ) : (
            <div className="flex flex-col items-center gap-3">
              <Upload size={32} className="text-gray-600" />
              <div>
                <p className="text-sm text-gray-400">Glissez une vidéo ici</p>
                <p className="text-xs text-gray-600 mt-1">
                  ou cliquez pour parcourir — MP4, AVI, MKV, MOV (max 200 Mo)
                </p>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── Sélection des UCs ── */}
      {!job && file && (
        <div className="mb-6">
          <p className="text-xs font-medium text-gray-400 mb-3">
            Cas d'utilisation à détecter :
          </p>
          <div className="flex flex-wrap gap-2 mb-4">
            <button
              onClick={() => setSelectedUCs(UC_OPTIONS.map(u => u.id))}
              className="text-xs px-2.5 py-1 rounded-full border border-gray-700 text-gray-400 hover:border-gray-500 transition-all"
            >
              Tout sélectionner
            </button>
            <button
              onClick={() => setSelectedUCs([])}
              className="text-xs px-2.5 py-1 rounded-full border border-gray-700 text-gray-400 hover:border-gray-500 transition-all"
            >
              Tout désélectionner
            </button>
          </div>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
            {UC_OPTIONS.map(uc => (
              <button
                key={uc.id}
                onClick={() => toggleUC(uc.id)}
                className={`
                  flex items-center gap-2 px-3 py-2 rounded-lg border text-xs text-left transition-all
                  ${selectedUCs.includes(uc.id)
                    ? 'border-opacity-60 bg-opacity-10 text-gray-200'
                    : 'border-gray-700 text-gray-500 hover:border-gray-600'
                  }
                `}
                style={selectedUCs.includes(uc.id) ? {
                  borderColor:     uc.color + '80',
                  backgroundColor: uc.color + '10',
                } : {}}
              >
                <div
                  className="w-2 h-2 rounded-full flex-shrink-0"
                  style={{ backgroundColor: selectedUCs.includes(uc.id) ? uc.color : '#4b5563' }}
                />
                {uc.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* ── Bouton Analyser ── */}
      {!job && file && (
        <button
          onClick={handleAnalyze}
          disabled={uploading || selectedUCs.length === 0}
          className="flex items-center gap-2 px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500
                     text-white text-sm font-medium rounded-lg transition-all
                     disabled:opacity-40 disabled:cursor-not-allowed mb-8"
        >
          {uploading
            ? <span className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
            : <Play size={14} />
          }
          {uploading ? 'Upload en cours...' : "Lancer l'analyse"}
        </button>
      )}

      {/* ── Progression ── */}
      {job && (
        <div className="card p-5 mb-6">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              {job.status === 'done'  && <CheckCircle size={16} className="text-green-400" />}
              {job.status === 'error' && <XCircle     size={16} className="text-red-400"   />}
              {isRunning && (
                <span className="w-4 h-4 border-2 border-indigo-400 border-t-transparent rounded-full animate-spin" />
              )}
              <span className="text-sm font-medium text-gray-200">
                {STATUS_LABELS[job.status] || job.status}
              </span>
            </div>

            {(job.status === 'done' || job.status === 'error') && (
              <button
                onClick={handleReset}
                className="text-xs text-gray-500 hover:text-gray-300 flex items-center gap-1"
              >
                <Trash2 size={11} /> Nouveau test
              </button>
            )}
          </div>

          {/* Barre de progression */}
          <div className="h-2 bg-gray-800 rounded-full overflow-hidden mb-2">
            <div
              className={`h-full rounded-full transition-all duration-500 ${
                job.status === 'error' ? 'bg-red-500'   :
                job.status === 'done'  ? 'bg-green-500' : 'bg-indigo-500'
              }`}
              style={{ width: `${job.progress}%` }}
            />
          </div>

          <div className="flex items-center justify-between text-xs text-gray-500">
            <span>{job.filename}</span>
            <span>
              {job.status === 'done'
                ? `${job.processed} frames en ${job.duration_s}s`
                : `${job.processed} / ${job.total_frames || '?'} frames`
              }
            </span>
          </div>

          {/* Infos vidéo */}
          {job.video_info && (
            <div className="flex gap-4 mt-3 text-xs text-gray-600">
              <span>{job.video_info.width}×{job.video_info.height}</span>
              <span>{job.video_info.fps} FPS</span>
              <span>{job.video_info.duration}s</span>
            </div>
          )}

          {/* Erreur */}
          {job.error && (
            <div className="mt-3 p-3 bg-red-900/20 border border-red-800/40 rounded-lg text-xs text-red-400">
              {job.error}
            </div>
          )}
        </div>
      )}

      {/* ── Statistiques ── */}
      {job?.status === 'done' && job.stats?.total_alerts !== undefined && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-6">
          <div className="card p-4 text-center">
            <p className="text-2xl font-bold text-gray-100">{job.stats.total_alerts}</p>
            <p className="text-xs text-gray-500 mt-1">Alertes totales</p>
          </div>
          <div className="card p-4 text-center">
            <p className="text-2xl font-bold text-gray-100">{job.stats.frames_analyzed}</p>
            <p className="text-xs text-gray-500 mt-1">Frames analysées</p>
          </div>
          <div className="card p-4 text-center">
            <p className="text-2xl font-bold text-gray-100">{job.stats.analysis_time}s</p>
            <p className="text-xs text-gray-500 mt-1">Temps d'analyse</p>
          </div>
          <div className="card p-4 text-center">
            <p className="text-2xl font-bold text-indigo-400">×{job.stats.speed_factor}</p>
            <p className="text-xs text-gray-500 mt-1">Vitesse vs temps réel</p>
          </div>
        </div>
      )}

      {/* ── Résumé par type ── */}
      {job?.status === 'done' && job.stats?.by_type && Object.keys(job.stats.by_type).length > 0 && (
        <div className="card p-4 mb-6">
          <p className="text-xs font-medium text-gray-400 mb-3">Alertes par type</p>
          <div className="flex flex-wrap gap-2">
            {Object.entries(job.stats.by_type).map(([type, count]) => (
              <div
                key={type}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs"
                style={{
                  backgroundColor: (EVENT_COLORS[type as EventType] || '#6b7280') + '20',
                  color:            EVENT_COLORS[type as EventType] || '#9ca3af',
                  border:          `1px solid ${(EVENT_COLORS[type as EventType] || '#6b7280')}40`,
                }}
              >
                <span className="font-medium">{count}</span>
                <span>{EVENT_LABELS[type as EventType] || type}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Liste des alertes ── */}
      {job && job.alerts.length > 0 && (
        <div className="card overflow-hidden">
          <button
            onClick={() => setExpandedAlerts(v => !v)}
            className="w-full flex items-center justify-between px-4 py-3 hover:bg-gray-800/50 transition-all"
          >
            <div className="flex items-center gap-2">
              <AlertTriangle size={14} className="text-yellow-400" />
              <span className="text-sm font-medium text-gray-200">
                {job.alerts.length} alerte{job.alerts.length > 1 ? 's' : ''} détectée{job.alerts.length > 1 ? 's' : ''}
              </span>
            </div>
            {expandedAlerts
              ? <ChevronUp   size={14} className="text-gray-500" />
              : <ChevronDown size={14} className="text-gray-500" />
            }
          </button>

          {expandedAlerts && (
            <div className="border-t border-gray-700/50 divide-y divide-gray-700/30 max-h-96 overflow-y-auto">
              {job.alerts.map((alert, i) => (
                <div key={i} className="flex items-center gap-3 px-4 py-2.5">
                  <div
                    className="w-2 h-2 rounded-full flex-shrink-0"
                    style={{ backgroundColor: EVENT_COLORS[alert.event_type] || '#6b7280' }}
                  />
                  <span
                    className="text-xs font-medium w-28 flex-shrink-0"
                    style={{ color: EVENT_COLORS[alert.event_type] || '#9ca3af' }}
                  >
                    {EVENT_LABELS[alert.event_type] || alert.event_type}
                  </span>
                  <div className="flex items-center gap-1 text-xs text-gray-500 w-16 flex-shrink-0">
                    <Clock size={10} />
                    <span>{alert.time_label}</span>
                  </div>
                  <span className="text-xs text-gray-600 w-20 flex-shrink-0">
                    frame {alert.frame}
                  </span>
                  <div className="flex items-center gap-1.5 flex-1">
                    <div className="flex-1 h-1 bg-gray-800 rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width:           `${alert.confidence * 100}%`,
                          backgroundColor: EVENT_COLORS[alert.event_type] || '#6b7280',
                        }}
                      />
                    </div>
                    <span className="text-xs text-gray-600 w-10 text-right flex-shrink-0">
                      {Math.round(alert.confidence * 100)}%
                    </span>
                  </div>
                  {alert.person_ids.length > 0 && (
                    <span className="text-xs text-gray-600 flex-shrink-0">
                      #{alert.person_ids.join(', #')}
                    </span>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* ── Message si aucune alerte ── */}
      {job?.status === 'done' && job.alerts.length === 0 && (
        <div className="card p-8 text-center">
          <CheckCircle size={32} className="text-green-400 mx-auto mb-3" />
          <p className="text-sm text-gray-400">Aucun comportement suspect détecté</p>
          <p className="text-xs text-gray-600 mt-1">
            La vidéo ne contient pas de comportements correspondant aux UCs sélectionnés.
          </p>
        </div>
      )}
    </div>
  )
}