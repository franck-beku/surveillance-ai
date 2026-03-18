import { useState, useCallback, useEffect } from 'react'
import { CameraFeed } from '@/components/CameraFeed'
import { AlertPanel }  from '@/components/AlertPanel'
import { useAlerts }   from '@/hooks/useAlerts'
import { useWebSocket } from '@/hooks/useWebSocket'
import { camerasApi }  from '@/services/api'
import type { Camera, Alert } from '@/types'
import { Activity, Camera as CameraIcon, AlertTriangle, Clock } from 'lucide-react'
import { formatDistanceToNow } from 'date-fns'
import { fr } from 'date-fns/locale'

export function Dashboard() {
  const [cameras, setCameras]  = useState<Camera[]>([])

  const {
    alerts, stats, addLiveAlert,
    acknowledge, markFalsePositive, remove,
  } = useAlerts()

  // Caméras avec alertes actives
  const alertCameraIds = new Set(
    alerts.filter(a => a.status === 'new').map(a => a.camera_id)
  )

  // WebSocket
  const handleNewAlert = useCallback((alert: Alert) => {
    addLiveAlert(alert)
  }, [addLiveAlert])

  const { connected } = useWebSocket({ onAlert: handleNewAlert })

  // Charger les caméras
  useEffect(() => {
    camerasApi.getAll().then(setCameras).catch(() => {})
  }, [])

  return (
    <div className="flex h-full overflow-hidden">

      {/* Zone principale */}
      <main className="flex-1 flex flex-col overflow-hidden">

        {/* Stats bar */}
        <div className="flex items-center gap-4 px-4 py-3 border-b border-gray-700/50 flex-shrink-0">
          <StatCard
            icon={<CameraIcon size={13} />}
            label="Caméras actives"
            value={stats?.active_cameras ?? cameras.filter(c => c.active).length}
            color="indigo"
          />
          <StatCard
            icon={<AlertTriangle size={13} />}
            label="Alertes aujourd'hui"
            value={stats?.total_alerts_today ?? 0}
            color="yellow"
          />
          <StatCard
            icon={<Activity size={13} />}
            label="Critiques"
            value={stats?.critical_alerts ?? 0}
            color="red"
          />
          {stats?.last_alert_at && (
            <div className="flex items-center gap-1.5 text-xs text-gray-500 ml-auto">
              <Clock size={11} />
              Dernière alerte {formatDistanceToNow(new Date(stats.last_alert_at), { addSuffix: true, locale: fr })}
            </div>
          )}

          {/* Statut WS */}
          <div className={`flex items-center gap-1.5 text-xs ml-auto ${connected ? 'text-green-400' : 'text-red-400'}`}>
            <span className={`w-1.5 h-1.5 rounded-full ${connected ? 'bg-green-400 animate-pulse' : 'bg-red-400'}`} />
            {connected ? 'Connecté' : 'Déconnecté'}
          </div>
        </div>

        {/* Grille caméras */}
        <div className="flex-1 overflow-y-auto p-4">
          {cameras.length === 0 ? (
            <div className="flex flex-col items-center justify-center h-full gap-3 text-gray-600">
              <CameraIcon size={32} className="opacity-20" />
              <p className="text-sm">Aucune caméra configurée</p>
              <p className="text-xs text-gray-700">Ajoutez une caméra dans Paramètres</p>
            </div>
          ) : (
            <div className={`grid gap-3 ${
              cameras.length === 1 ? 'grid-cols-1 max-w-2xl' :
              cameras.length <= 4 ? 'grid-cols-2' :
              'grid-cols-3'
            }`}>
              {cameras.map(cam => (
                <CameraFeed
                  key={cam.id}
                  camera={cam}
                  hasAlert={alertCameraIds.has(cam.id)}
                />
              ))}
            </div>
          )}
        </div>

      </main>

      {/* Panneau alertes */}
      <aside className="w-80 flex-shrink-0 border-l border-gray-700/50 bg-gray-900/50">
        <AlertPanel
          alerts={alerts}
          onAcknowledge={acknowledge}
          onFalsePositive={markFalsePositive}
          onDelete={remove}
        />
      </aside>

    </div>
  )
}

// ─── Composant stat ───────────────────────────────────────────
function StatCard({ icon, label, value, color }: {
  icon: React.ReactNode
  label: string
  value: number
  color: 'indigo' | 'yellow' | 'red' | 'green'
}) {
  const colors = {
    indigo: 'text-indigo-400 bg-indigo-600/10',
    yellow: 'text-yellow-400 bg-yellow-600/10',
    red:    'text-red-400    bg-red-600/10',
    green:  'text-green-400  bg-green-600/10',
  }
  return (
    <div className="flex items-center gap-2.5">
      <div className={`p-1.5 rounded-lg ${colors[color]}`}>{icon}</div>
      <div>
        <p className="text-lg font-semibold text-gray-100 leading-none">{value}</p>
        <p className="text-xs text-gray-500 mt-0.5">{label}</p>
      </div>
    </div>
  )
}