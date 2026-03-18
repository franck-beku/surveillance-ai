import { useEffect, useRef, useState, useCallback } from 'react'
import type { WSMessage, Alert } from '@/types'

interface UseWebSocketOptions {
  onAlert?: (alert: Alert) => void
  reconnectDelay?: number
}

interface WSState {
  connected: boolean
  error: string | null
  reconnectCount: number
}

export function useWebSocket({ onAlert, reconnectDelay = 3000 }: UseWebSocketOptions = {}) {
  const wsRef        = useRef<WebSocket | null>(null)
  const timerRef     = useRef<ReturnType<typeof setTimeout> | null>(null)
  const mountedRef   = useRef(true)

  const [state, setState] = useState<WSState>({
    connected: false,
    error: null,
    reconnectCount: 0,
  })

  const connect = useCallback(() => {
    if (!mountedRef.current) return

    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const url      = `${protocol}://${window.location.host}/ws/alerts`
    const ws       = new WebSocket(url)
    wsRef.current  = ws

    ws.onopen = () => {
      if (!mountedRef.current) return
      setState(s => ({ ...s, connected: true, error: null }))
    }

    ws.onmessage = (event) => {
      if (!mountedRef.current) return
      try {
        const msg: WSMessage = JSON.parse(event.data)
        if (msg.type === 'alert' && msg.payload && onAlert) {
          onAlert(msg.payload as Alert)
        }
      } catch {
        // message non JSON ignoré
      }
    }

    ws.onerror = () => {
      if (!mountedRef.current) return
      setState(s => ({ ...s, error: 'Erreur de connexion WebSocket' }))
    }

    ws.onclose = () => {
      if (!mountedRef.current) return
      setState(s => ({ ...s, connected: false, reconnectCount: s.reconnectCount + 1 }))
      // Reconnexion automatique
      timerRef.current = setTimeout(connect, reconnectDelay)
    }
  }, [onAlert, reconnectDelay])

  useEffect(() => {
    mountedRef.current = true
    connect()

    return () => {
      mountedRef.current = false
      if (timerRef.current) clearTimeout(timerRef.current)
      wsRef.current?.close()
    }
  }, [connect])

  const disconnect = useCallback(() => {
    if (timerRef.current) clearTimeout(timerRef.current)
    wsRef.current?.close()
  }, [])

  return { ...state, disconnect }
}