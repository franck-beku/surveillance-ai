import { EVENT_LABELS, EVENT_COLORS, SEVERITY_COLORS } from '@/types'
import type { EventType, AlertSeverity } from '@/types'
import clsx from 'clsx'

interface EventBadgeProps {
  type: EventType
  size?: 'sm' | 'md'
}

export function EventBadge({ type, size = 'md' }: EventBadgeProps) {
  const color = EVENT_COLORS[type]
  const label = EVENT_LABELS[type]

  return (
    <span
      className={clsx(
        'inline-flex items-center gap-1.5 rounded-full font-medium',
        size === 'sm' ? 'px-2 py-0.5 text-xs' : 'px-2.5 py-1 text-xs'
      )}
      style={{
        backgroundColor: color + '20',
        color,
        border: `1px solid ${color}40`,
      }}
    >
      <span
        className="w-1.5 h-1.5 rounded-full flex-shrink-0"
        style={{ backgroundColor: color }}
      />
      {label}
    </span>
  )
}

interface SeverityBadgeProps {
  severity: AlertSeverity
}

const SEVERITY_LABELS: Record<AlertSeverity, string> = {
  critical: 'Critique',
  high:     'Élevé',
  medium:   'Moyen',
  low:      'Faible',
}

export function SeverityBadge({ severity }: SeverityBadgeProps) {
  const color = SEVERITY_COLORS[severity]

  return (
    <span
      className="inline-flex items-center px-2 py-0.5 rounded text-xs font-medium"
      style={{
        backgroundColor: color + '20',
        color,
      }}
    >
      {SEVERITY_LABELS[severity]}
    </span>
  )
}