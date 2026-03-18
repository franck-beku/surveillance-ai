import { useState } from 'react'
import { useAlerts } from '@/hooks/useAlerts'
import { AlertCard } from '@/components/AlertCard'
import { EventBadge } from '@/components/StatusBadge'
import { RefreshCw, Filter } from 'lucide-react'
import type { EventType, AlertFilters } from '@/types'
import { EVENT_LABELS } from '@/types'

const EVENT_TYPES = Object.keys(EVENT_LABELS) as EventType[]

export function AlertHistory() {
  const [filters, setFilters] = useState<AlertFilters>({})
  const { alerts, loading, error, refresh, acknowledge, markFalsePositive, remove } = useAlerts(filters)

  const setEventType = (type: EventType | undefined) => {
    setFilters(f => ({ ...f, event_type: type }))
  }

  return (
    <div className="h-full flex flex-col overflow-hidden">
      <div className="flex items-center gap-3 px-4 py-3 border-b border-gray-700/50 flex-shrink-0 flex-wrap">
        <div className="flex items-center gap-1.5 text-xs text-gray-400">
          <Filter size={12} /> Filtrer :
        </div>
        <button
          onClick={() => setEventType(undefined)}
          className={`text-xs px-2.5 py-1 rounded-full border transition-all ${
            !filters.event_type
              ? 'bg-indigo-600 border-indigo-500 text-white'
              : 'border-gray-700 text-gray-400 hover:border-gray-500'
          }`}
        >
          Tous
        </button>
        {EVENT_TYPES.map(type => (
          <button
            key={type}
            onClick={() => setEventType(filters.event_type === type ? undefined : type)}
            className="text-xs px-2.5 py-1 rounded-full border border-gray-700 text-gray-400 hover:border-gray-500 transition-all"
          >
            {EVENT_LABELS[type]}
          </button>
        ))}
        <div className="flex-1" />
        <span className="text-xs text-gray-500">{alerts.length} alerte{alerts.length !== 1 ? 's' : ''}</span>
        <button onClick={refresh} className="btn-ghost text-xs" disabled={loading}>
          <RefreshCw size={12} className={loading ? 'animate-spin' : ''} />
          Actualiser
        </button>
      </div>
      <div className="flex-1 overflow-y-auto p-4">
        {error && <div className="text-red-400 text-sm text-center py-8">{error}</div>}
        {loading && (
          <div className="flex items-center justify-center py-16">
            <div className="w-6 h-6 border-2 border-indigo-500 border-t-transparent rounded-full animate-spin" />
          </div>
        )}
        {!loading && alerts.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full gap-2 text-gray-600">
            <p className="text-sm">Aucune alerte</p>
          </div>
        )}
        {!loading && (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
            {alerts.map(alert => (
              <AlertCard
                key={alert.id}
                alert={alert}
                onAcknowledge={acknowledge}
                onFalsePositive={markFalsePositive}
                onDelete={remove}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}