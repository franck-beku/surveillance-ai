import { useState, useCallback } from 'react'
import { Video, VideoOff, Maximize2, Circle } from 'lucide-react'
import { mediaUrl } from '@/services/api'
import type { Camera } from '@/types'
import clsx from 'clsx'

interface CameraFeedProps {
  camera: Camera
  hasAlert?: boolean
  onExpand?: (camera: Camera) => void
}

export function CameraFeed({ camera, hasAlert = false, onExpand }: CameraFeedProps) {
  const [loaded,  setLoaded]  = useState(false)
  const [errored, setErrored] = useState(false)

  const handleLoad  = useCallback(() => { setLoaded(true);  setErrored(false) }, [])
  const handleError = useCallback(() => { setErrored(true); setLoaded(false)  }, [])

  const streamUrl = mediaUrl.stream(camera.id)

  return (
    <div className={clsx(
      'card relative overflow-hidden aspect-video flex flex-col group',
      hasAlert && 'ring-2 ring-red-500/70 ring-offset-1 ring-offset-gray-950'
    )}>

      {/* Flux MJPEG */}
      {camera.active && !errored ? (
        <img
          src={streamUrl}
          alt={camera.name}
          onLoad={handleLoad}
          onError={handleError}
          className={clsx(
            'w-full h-full object-cover transition-opacity duration-300',
            loaded ? 'opacity-100' : 'opacity-0'
          )}
        />
      ) : (
        <div className="w-full h-full bg-gray-900 flex items-center justify-center">
          <div className="flex flex-col items-center gap-2 text-gray-600">
            <VideoOff size={24} />
            <span className="text-xs">{errored ? 'Flux indisponible' : 'Caméra inactive'}</span>
          </div>
        </div>
      )}

      {/* Overlay chargement */}
      {camera.active && !loaded && !errored && (
        <div className="absolute inset-0 bg-gray-900 flex items-center justify-center">
          <div className="w-6 h-6 border-2 border-indigo-500 border-t-transparent rounded-full animate-spin" />
        </div>
      )}

      {/* Barre info bas */}
      <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/80 to-transparent px-2.5 py-2
                      opacity-0 group-hover:opacity-100 transition-opacity duration-200 flex items-center justify-between">
        <div className="flex items-center gap-1.5">
          <Video size={11} className="text-gray-300" />
          <span className="text-xs text-gray-200 font-medium">{camera.name}</span>
          <span className="text-xs text-gray-500">{camera.location}</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-gray-400 font-mono">{camera.fps} fps</span>
          {onExpand && (
            <button
              onClick={() => onExpand(camera)}
              className="text-gray-400 hover:text-white transition-colors"
            >
              <Maximize2 size={11} />
            </button>
          )}
        </div>
      </div>

      {/* Indicateur alerte */}
      {hasAlert && (
        <div className="absolute top-2 right-2 flex items-center gap-1 bg-red-600/90 text-white
                        text-xs px-2 py-0.5 rounded-full font-medium">
          <Circle size={6} className="fill-white animate-pulse-fast" />
          ALERTE
        </div>
      )}

      {/* Indicateur live */}
      {camera.active && loaded && !hasAlert && (
        <div className="absolute top-2 left-2 flex items-center gap-1 bg-black/50 text-xs
                        text-gray-300 px-2 py-0.5 rounded-full">
          <Circle size={5} className="fill-green-400 text-green-400" />
          LIVE
        </div>
      )}

    </div>
  )
}