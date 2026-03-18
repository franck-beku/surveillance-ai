import { useRef, useEffect } from 'react'
import { Bell, RefreshCw } from 'lucide-react'
import { AlertCard } from './AlertCard'
import type { Alert } from '@/types'

interface AlertPanelProps {
  alerts: Alert[]
  onAcknowledge:   (id: string) => void
  onFalsePositive: (id: string) => void
  onDelete:        (id: string) => void
}

export function AlertPanel({ alerts, onAcknowledge, onFalsePositive, onDelete }: AlertPanelProps) {
  const listRef  = useRef<HTMLDivElement>(null)
  const prevLen  = useRef(alerts.length)

  // Auto-scroll vers la nouvelle alerte en haut
  useEffect(() => {
    if (alerts.length > prevLen.current && listRef.current) {
      listRef.current.scrollTo({ top: 0, behavior: 'smooth' })
    }
    prevLen.current = alerts.length
  }, [alerts.length])

  const newCount = alerts.filter(a => a.status === 'new').length

  return (
    <aside className="flex flex-col h-full">

      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-gray-700/50 flex-shrink-0">
        <div className="flex items-center gap-2">
          <Bell size={14} className="text-gray-400" />
          <span className="text-sm font-medium text-gray-200">Alertes</span>
          {newCount > 0 && (
            <span className="bg-red-600 text-white text-xs font-bold px-1.5 py-0.5 rounded-full min-w-[20px] text-center">
              {newCount}
            </span>
          )}
        </div>
        <span className="text-xs text-gray-500">{alerts.length} total</span>
      </div>

      {/* Liste */}
      <div ref={listRef} className="flex-1 overflow-y-auto p-3 flex flex-col gap-2">
        {alerts.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full gap-3 text-gray-600">
            <RefreshCw size={24} className="opacity-30" />
            <p className="text-sm">Aucune alerte</p>
          </div>
        ) : (
          alerts.map(alert => (
            <div key={alert.id} className="animate-slide-in">
              <AlertCard
                alert={alert}
                compact
                onAcknowledge={onAcknowledge}
                onFalsePositive={onFalsePositive}
                onDelete={onDelete}
              />
            </div>
          ))
        )}
      </div>

    </aside>
  )
}