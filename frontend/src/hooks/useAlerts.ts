import { useState, useEffect, useCallback, useRef } from 'react'
import { alertsApi } from '@/services/api'
import type { Alert, AlertFilters, DashboardStats } from '@/types'

const MAX_LIVE_ALERTS = 100

export function useAlerts(filters?: AlertFilters) {
  const [alerts, setAlerts]     = useState<Alert[]>([])
  const [stats, setStats]       = useState<DashboardStats | null>(null)
  const [loading, setLoading]   = useState(true)
  const [error, setError]       = useState<string | null>(null)
  const mountedRef              = useRef(true)

  const fetchAlerts = useCallback(async () => {
    try {
      setLoading(true)
      const [data, statsData] = await Promise.all([
        alertsApi.getAll(filters),
        alertsApi.getStats(),
      ])
      if (mountedRef.current) {
        setAlerts(data)
        setStats(statsData)
        setError(null)
      }
    } catch {
      if (mountedRef.current) setError('Impossible de charger les alertes')
    } finally {
      if (mountedRef.current) setLoading(false)
    }
  }, [filters])

  useEffect(() => {
    mountedRef.current = true
    fetchAlerts()
    return () => { mountedRef.current = false }
  }, [fetchAlerts])

  // Ajouter une alerte temps réel (appelé depuis WebSocket)
  const addLiveAlert = useCallback((alert: Alert) => {
    setAlerts(prev => {
      const updated = [alert, ...prev]
      return updated.slice(0, MAX_LIVE_ALERTS)
    })
    setStats(prev => prev
      ? {
          ...prev,
          total_alerts_today: prev.total_alerts_today + 1,
          critical_alerts: alert.severity === 'critical'
            ? prev.critical_alerts + 1
            : prev.critical_alerts,
          last_alert_at: alert.timestamp,
        }
      : prev
    )
  }, [])

  const acknowledge = useCallback(async (id: string) => {
    try {
      const updated = await alertsApi.acknowledge(id)
      setAlerts(prev => prev.map(a => a.id === id ? updated : a))
    } catch {
      setError('Échec de l\'acquittement')
    }
  }, [])

  const markFalsePositive = useCallback(async (id: string) => {
    try {
      const updated = await alertsApi.markFalsePositive(id)
      setAlerts(prev => prev.map(a => a.id === id ? updated : a))
    } catch {
      setError('Échec de la mise à jour')
    }
  }, [])

  const remove = useCallback(async (id: string) => {
    try {
      await alertsApi.delete(id)
      setAlerts(prev => prev.filter(a => a.id !== id))
    } catch {
      setError('Échec de la suppression')
    }
  }, [])

  return {
    alerts,
    stats,
    loading,
    error,
    refresh: fetchAlerts,
    addLiveAlert,
    acknowledge,
    markFalsePositive,
    remove,
  }
}