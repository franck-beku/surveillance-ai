import { formatDistanceToNow } from 'date-fns'
import { fr } from 'date-fns/locale'
import { Check, X, AlertTriangle, Play } from 'lucide-react'
import { EventBadge, SeverityBadge } from './StatusBadge'
import { mediaUrl } from '@/services/api'
import type { Alert } from '@/types'
import clsx from 'clsx'

interface AlertCardProps {
  alert: Alert
  onAcknowledge?:     (id: string) => void
  onFalsePositive?:   (id: string) => void
  onDelete?:          (id: string) => void
  compact?: boolean
}

export function AlertCard({
  alert,
  onAcknowledge,
  onFalsePositive,
  onDelete,
  compact = false,
}: AlertCardProps) {
  const isNew = alert.status === 'new'
  const timeAgo = formatDistanceToNow(new Date(alert.timestamp), {
    addSuffix: true, locale: fr,
  })

  return (
    <div className={clsx(
      'card p-3 flex gap-3 transition-all duration-200 group',
      isNew && 'border-l-2 border-l-red-500',
      !isNew && 'opacity-70 hover:opacity-90'
    )}>

      {/* Miniature image */}
      {alert.image_path && !compact ? (
        <div className="w-20 h-14 rounded-lg overflow-hidden flex-shrink-0 bg-gray-900">
          <img
            src={mediaUrl.image(alert.image_path)}
            alt="capture"
            className="w-full h-full object-cover"
          />
        </div>
      ) : (
        <div className="w-10 h-10 rounded-lg flex-shrink-0 bg-gray-900 flex items-center justify-center">
          <AlertTriangle size={16} className="text-gray-500" />
        </div>
      )}

      {/* Contenu */}
      <div className="flex-1 min-w-0">
        <div className="flex items-start justify-between gap-2 mb-1">
          <div className="flex items-center gap-2 flex-wrap">
            <EventBadge type={alert.event_type} size="sm" />
            <SeverityBadge severity={alert.severity} />
          </div>
          <span className="text-xs text-gray-500 flex-shrink-0 font-mono">{timeAgo}</span>
        </div>

        <p className="text-xs text-gray-400 truncate mb-1">
          <span className="text-gray-300">{alert.camera_name}</span>
          {alert.person_ids.length > 0 && (
            <span className="text-gray-600 ml-1">
              · {alert.person_ids.length} personne{alert.person_ids.length > 1 ? 's' : ''}
            </span>
          )}
        </p>

        <div className="flex items-center justify-between">
          <span className="text-xs text-gray-600 font-mono">
            {(alert.confidence * 100).toFixed(0)}% confiance
          </span>

          {/* Actions */}
          <div className="flex items-center gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
            {alert.video_path && (
              <a
                href={mediaUrl.video(alert.video_path)}
                target="_blank"
                rel="noreferrer"
                className="btn-ghost p-1 rounded"
                title="Voir le clip"
              >
                <Play size={12} />
              </a>
            )}
            {isNew && onAcknowledge && (
              <button
                onClick={() => onAcknowledge(alert.id)}
                className="btn-ghost p-1 rounded text-green-400 hover:text-green-300"
                title="Acquitter"
              >
                <Check size={12} />
              </button>
            )}
            {onFalsePositive && (
              <button
                onClick={() => onFalsePositive(alert.id)}
                className="btn-ghost p-1 rounded text-yellow-400 hover:text-yellow-300"
                title="Faux positif"
              >
                <X size={12} />
              </button>
            )}
            {onDelete && (
              <button
                onClick={() => onDelete(alert.id)}
                className="btn-ghost p-1 rounded text-red-400 hover:text-red-300"
                title="Supprimer"
              >
                <X size={12} />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}