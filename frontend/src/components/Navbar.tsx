import { Link, useLocation } from 'react-router-dom'
import { Video, Bell, History, Settings, Wifi, WifiOff, FlaskConical } from 'lucide-react'
import clsx from 'clsx'

interface NavbarProps {
  wsConnected: boolean
  newAlertsCount: number
  onClearAlerts: () => void
}

const NAV_ITEMS = [
  { path: '/',         label: 'Dashboard',  icon: Video },
  { path: '/history',  label: 'Historique', icon: History },
  { path: '/test',     label: 'Test vidéo', icon: FlaskConical },
  { path: '/settings', label: 'Paramètres', icon: Settings },
]

export function Navbar({ wsConnected, newAlertsCount, onClearAlerts }: NavbarProps) {
  const { pathname } = useLocation()

  return (
    <header className="h-14 bg-gray-900 border-b border-gray-700/50 flex items-center px-4 gap-6 z-50 flex-shrink-0">

      {/* Logo */}
      <div className="flex items-center gap-2.5 mr-2">
        <div className="w-7 h-7 rounded-lg bg-indigo-600 flex items-center justify-center">
          <Video size={14} className="text-white" />
        </div>
        <span className="text-sm font-semibold text-gray-100 tracking-wide">
          Surveillance<span className="text-indigo-400"> AI</span>
        </span>
      </div>

      {/* Navigation */}
      <nav className="flex items-center gap-1">
        {NAV_ITEMS.map(({ path, label, icon: Icon }) => (
          <Link
            key={path}
            to={path}
            className={clsx(
              'flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm transition-all duration-150',
              pathname === path
                ? 'bg-gray-700 text-gray-100'
                : 'text-gray-400 hover:text-gray-200 hover:bg-gray-800'
            )}
          >
            <Icon size={14} />
            {label}
          </Link>
        ))}
      </nav>

      {/* Spacer */}
      <div className="flex-1" />

      {/* Alertes non lues */}
      {newAlertsCount > 0 && (
        <button
          onClick={onClearAlerts}
          className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-red-600/20 border border-red-600/30
                     text-red-400 text-sm hover:bg-red-600/30 transition-all duration-150"
        >
          <Bell size={13} className="animate-pulse-fast" />
          <span className="font-medium">{newAlertsCount}</span>
          <span className="text-xs text-red-400/70">nouvelle{newAlertsCount > 1 ? 's' : ''}</span>
        </button>
      )}

      {/* Statut WebSocket */}
      <div className={clsx(
        'flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border',
        wsConnected
          ? 'bg-green-600/10 text-green-400 border-green-600/20'
          : 'bg-red-600/10  text-red-400  border-red-600/20'
      )}>
        {wsConnected
          ? <><Wifi size={11} /><span>En ligne</span></>
          : <><WifiOff size={11} /><span>Hors ligne</span></>
        }
      </div>

    </header>
  )
}