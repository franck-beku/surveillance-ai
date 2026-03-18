import { useState, useRef, useCallback, useEffect } from 'react'
import { Trash2, Check, Plus, Undo } from 'lucide-react'
import { zonesApi } from '@/services/api'
import type { Camera, Zone } from '@/types'

interface ZoneEditorProps {
  camera: Camera
  onSave?: (zone: Zone) => void
  onClose?: () => void
}

type Point = [number, number]

const ZONE_COLORS = ['#ef4444', '#f97316', '#a855f7', '#3b82f6', '#22c55e']

export function ZoneEditor({ camera, onSave, onClose }: ZoneEditorProps) {
  const canvasRef             = useRef<HTMLCanvasElement>(null)
  const containerRef          = useRef<HTMLDivElement>(null)
  const [points, setPoints]   = useState<Point[]>([])
  const [zoneName, setZoneName] = useState('')
  const [color, setColor]     = useState(ZONE_COLORS[0])
  const [saving, setSaving]   = useState(false)
  const [cursor, setCursor]   = useState({ x: 0, y: 0, visible: false })

  // ── Dessiner le polygone ──────────────────────────────────
  const draw = useCallback(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    ctx.clearRect(0, 0, canvas.width, canvas.height)

    if (points.length < 1) return

    const px = points.map(([x, y]) => [
      x * canvas.width,
      y * canvas.height,
    ] as Point)

    // Remplissage zone
    ctx.beginPath()
    ctx.moveTo(px[0][0], px[0][1])
    px.slice(1).forEach(([x, y]) => ctx.lineTo(x, y))
    ctx.closePath()
    ctx.fillStyle   = color + '35'
    ctx.fill()

    // Contour pointillé
    ctx.strokeStyle = color
    ctx.lineWidth   = 2
    ctx.setLineDash([6, 3])
    ctx.stroke()

    // Points du polygone
    px.forEach(([x, y], i) => {
      ctx.beginPath()
      ctx.arc(x, y, i === 0 ? 7 : 5, 0, Math.PI * 2)
      ctx.fillStyle   = i === 0 ? color : '#ffffff'
      ctx.fill()
      ctx.strokeStyle = color
      ctx.lineWidth   = 2
      ctx.setLineDash([])
      ctx.stroke()

      // Numéro du point
      ctx.fillStyle = i === 0 ? '#fff' : color
      ctx.font      = 'bold 9px sans-serif'
      ctx.textAlign = 'center'
      ctx.fillText(String(i + 1), x, y + 3.5)
    })

    // Ligne vers le curseur (preview du prochain point)
    if (cursor.visible && px.length > 0) {
      const last = px[px.length - 1]
      ctx.beginPath()
      ctx.moveTo(last[0], last[1])
      ctx.lineTo(cursor.x * canvas.width, cursor.y * canvas.height)
      ctx.strokeStyle = color + '80'
      ctx.lineWidth   = 1.5
      ctx.setLineDash([4, 4])
      ctx.stroke()
    }
  }, [points, color, cursor])

  useEffect(() => { draw() }, [draw])

  // ── Gestion du canvas ─────────────────────────────────────
  const getRelativePos = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    if (!canvas) return { x: 0, y: 0 }
    const rect = canvas.getBoundingClientRect()
    return {
      x: (e.clientX - rect.left) / rect.width,
      y: (e.clientY - rect.top)  / rect.height,
    }
  }

  const handleMouseMove = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const { x, y } = getRelativePos(e)
    setCursor({ x, y, visible: true })
  }, [])

  const handleMouseLeave = useCallback(() => {
    setCursor(prev => ({ ...prev, visible: false }))
  }, [])

  const handleCanvasClick = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const { x, y } = getRelativePos(e)
    setPoints(prev => [...prev, [x, y]])
  }, [])

  const handleUndo = useCallback(() => {
    setPoints(prev => prev.slice(0, -1))
  }, [])

  // ── Sauvegarde ────────────────────────────────────────────
  const handleSave = useCallback(async () => {
    if (points.length < 3 || !zoneName.trim()) return
    setSaving(true)
    try {
      const zone = await zonesApi.create(camera.id, {
        name:    zoneName,
        polygon: points,
        active:  true,
        color,
      })
      onSave?.(zone)
    } catch {
      // silencieux
    } finally {
      setSaving(false)
    }
  }, [camera.id, color, onSave, points, zoneName])

  return (
    <div className="flex flex-col gap-4">

      {/* ── Canvas + flux vidéo ── */}
      <div
        ref={containerRef}
        className="relative rounded-xl overflow-hidden bg-gray-900 select-none"
        style={{ aspectRatio: '16/9' }}
      >
        {/* Image de fond — flux MJPEG figé pour le dessin */}
        <img
          src={`/video_feed/${camera.id}`}
          alt={camera.name}
          className="w-full h-full object-cover pointer-events-none"
          style={{ display: 'block' }}
        />

        {/* Canvas de dessin par-dessus — cursor crosshair toujours visible */}
        <canvas
          ref={canvasRef}
          width={640}
          height={360}
          onClick={handleCanvasClick}
          onMouseMove={handleMouseMove}
          onMouseLeave={handleMouseLeave}
          className="absolute inset-0 w-full h-full"
          style={{
            cursor:          'crosshair',
            pointerEvents:   'all',
            touchAction:     'none',
          }}
        />

        {/* Indicateur points */}
        <div className="absolute top-2 left-2 bg-black/70 backdrop-blur-sm text-xs text-gray-200 px-2.5 py-1.5 rounded-lg pointer-events-none">
          {points.length === 0
            ? '🖱 Cliquez pour placer les points'
            : `${points.length} point${points.length > 1 ? 's' : ''} — ${points.length >= 3 ? '✓ Zone valide' : `encore ${3 - points.length}`}`
          }
        </div>

        {/* Coordonnées curseur (debug) */}
        {cursor.visible && (
          <div className="absolute bottom-2 right-2 bg-black/60 text-xs text-gray-400 px-2 py-1 rounded pointer-events-none font-mono">
            {Math.round(cursor.x * 100)}% · {Math.round(cursor.y * 100)}%
          </div>
        )}
      </div>

      {/* ── Contrôles ── */}
      <div className="flex items-center gap-3 flex-wrap">
        <input
          type="text"
          value={zoneName}
          onChange={e => setZoneName(e.target.value)}
          placeholder="Nom de la zone…"
          className="flex-1 min-w-[160px] bg-gray-800 border border-gray-700 rounded-lg px-3 py-1.5
                     text-sm text-gray-200 placeholder-gray-500 focus:outline-none focus:border-indigo-500"
        />

        {/* Sélecteur couleur */}
        <div className="flex items-center gap-1.5">
          {ZONE_COLORS.map(c => (
            <button
              key={c}
              onClick={() => setColor(c)}
              className="w-5 h-5 rounded-full border-2 transition-all hover:scale-110"
              style={{
                backgroundColor: c,
                borderColor:     c === color ? '#ffffff' : 'transparent',
                transform:       c === color ? 'scale(1.2)' : 'scale(1)',
              }}
            />
          ))}
        </div>

        {/* Annuler dernier point */}
        <button
          onClick={handleUndo}
          disabled={points.length === 0}
          className="btn-ghost text-xs disabled:opacity-30"
          title="Annuler le dernier point"
        >
          <Undo size={12} /> Annuler
        </button>

        {/* Effacer tout */}
        <button
          onClick={() => setPoints([])}
          disabled={points.length === 0}
          className="btn-ghost text-xs disabled:opacity-30"
        >
          <Trash2 size={12} /> Effacer
        </button>

        {/* Enregistrer */}
        <button
          onClick={handleSave}
          disabled={points.length < 3 || !zoneName.trim() || saving}
          className="btn-primary text-xs disabled:opacity-40 disabled:cursor-not-allowed"
        >
          {saving
            ? <span className="w-3 h-3 border border-white border-t-transparent rounded-full animate-spin" />
            : <Check size={12} />
          }
          Enregistrer
        </button>

        {onClose && (
          <button onClick={onClose} className="btn-ghost text-xs">
            Annuler
          </button>
        )}
      </div>

      {/* Message d'aide */}
      {points.length < 3 && (
        <p className="text-xs text-gray-500 flex items-center gap-1">
          <Plus size={11} />
          Placez au moins 3 points pour définir la zone interdite
        </p>
      )}
    </div>
  )
}