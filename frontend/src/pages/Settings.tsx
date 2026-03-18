import { useState, useEffect } from 'react'
import { camerasApi } from '@/services/api'
import { ZoneEditor } from '@/components/ZoneEditor'
import type { Camera } from '@/types'
import { Plus, Trash2, Play, Square, MapPin } from 'lucide-react'

export function Settings() {
  const [cameras, setCameras]         = useState<Camera[]>([])
  const [loading, setLoading]         = useState(true)
  const [editZoneFor, setEditZoneFor] = useState<Camera | null>(null)
  const [newCam, setNewCam]           = useState({ name: '', source: '', location: '' })
  const [adding, setAdding]           = useState(false)

  useEffect(() => {
    camerasApi.getAll()
      .then(setCameras)
      .finally(() => setLoading(false))
  }, [])

  const handleAddCamera = async () => {
    if (!newCam.name || !newCam.source) return
    setAdding(true)
    try {
      const cam = await camerasApi.create({
        name: newCam.name,
        source: newCam.source,
        location: newCam.location,
        active: false,
        fps: 10,
        resolution: [640, 480],
      })
      setCameras(prev => [...prev, cam])
      setNewCam({ name: '', source: '', location: '' })
    } finally {
      setAdding(false)
    }
  }

  const handleToggle = async (cam: Camera) => {
    try {
      if (cam.active) {
        await camerasApi.stop(cam.id)
      } else {
        await camerasApi.start(cam.id)
      }
      setCameras(prev => prev.map(c => c.id === cam.id ? { ...c, active: !c.active } : c))
    } catch {}
  }

  const handleDelete = async (id: string) => {
    try {
      await camerasApi.delete(id)
      setCameras(prev => prev.filter(c => c.id !== id))
    } catch {}
  }

  return (
    <div className="h-full overflow-y-auto p-6 max-w-3xl mx-auto">
      <h1 className="text-lg font-semibold text-gray-100 mb-6">Paramètres</h1>
      <section className="mb-8">
        <h2 className="text-sm font-medium text-gray-300 mb-3">
          Caméras
          <span className="text-xs text-gray-600 font-normal ml-2">({cameras.length} configurée{cameras.length !== 1 ? 's' : ''})</span>
        </h2>
        <div className="flex flex-col gap-2 mb-4">
          {loading && <div className="text-xs text-gray-500 py-4 text-center">Chargement…</div>}
          {cameras.map(cam => (
            <div key={cam.id} className="card p-3 flex items-center gap-3">
              <div className={`w-2 h-2 rounded-full flex-shrink-0 ${cam.active ? 'bg-green-400' : 'bg-gray-600'}`} />
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-gray-200">{cam.name}</p>
                <p className="text-xs text-gray-500 font-mono truncate">{cam.source}</p>
              </div>
              <div className="flex items-center gap-1">
                <button onClick={() => setEditZoneFor(cam)} className="btn-ghost text-xs">
                  <MapPin size={12} /> Zones
                </button>
                <button
                  onClick={() => handleToggle(cam)}
                  className={`btn text-xs ${cam.active ? 'btn-danger' : 'btn-primary'}`}
                >
                  {cam.active ? <><Square size={11} /> Stop</> : <><Play size={11} /> Démarrer</>}
                </button>
                <button onClick={() => handleDelete(cam.id)} className="btn-ghost text-xs text-red-400">
                  <Trash2 size={12} />
                </button>
              </div>
            </div>
          ))}
        </div>
        <div className="card p-4">
          <p className="text-xs font-medium text-gray-400 mb-3 flex items-center gap-1.5">
            <Plus size={12} /> Ajouter une caméra
          </p>
          <div className="grid grid-cols-2 gap-2 mb-2">
            <input
              value={newCam.name}
              onChange={e => setNewCam(p => ({ ...p, name: e.target.value }))}
              placeholder="Nom (ex: Entrée principale)"
              className="bg-gray-900 border border-gray-700 rounded-lg px-3 py-1.5 text-sm text-gray-200 placeholder-gray-600 focus:outline-none focus:border-indigo-500 col-span-2"
            />
            <input
              value={newCam.source}
              onChange={e => setNewCam(p => ({ ...p, source: e.target.value }))}
              placeholder="Source : 0, rtsp://…, chemin vidéo"
              className="bg-gray-900 border border-gray-700 rounded-lg px-3 py-1.5 text-sm text-gray-200 placeholder-gray-600 focus:outline-none focus:border-indigo-500"
            />
            <input
              value={newCam.location}
              onChange={e => setNewCam(p => ({ ...p, location: e.target.value }))}
              placeholder="Lieu (optionnel)"
              className="bg-gray-900 border border-gray-700 rounded-lg px-3 py-1.5 text-sm text-gray-200 placeholder-gray-600 focus:outline-none focus:border-indigo-500"
            />
          </div>
          <button
            onClick={handleAddCamera}
            disabled={!newCam.name || !newCam.source || adding}
            className="btn-primary text-xs disabled:opacity-40 disabled:cursor-not-allowed"
          >
            {adding
              ? <span className="w-3 h-3 border border-white border-t-transparent rounded-full animate-spin" />
              : <Plus size={12} />
            }
            Ajouter
          </button>
        </div>
      </section>
      {editZoneFor && (
        <section className="mb-8">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-medium text-gray-300">
              Zones interdites — <span className="text-indigo-400">{editZoneFor.name}</span>
            </h2>
            <button onClick={() => setEditZoneFor(null)} className="btn-ghost text-xs">Fermer</button>
          </div>
          <ZoneEditor camera={editZoneFor} onClose={() => setEditZoneFor(null)} />
        </section>
      )}
    </div>
  )
}