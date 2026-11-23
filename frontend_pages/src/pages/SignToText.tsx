import {
  Camera,
  CameraOff,
  Loader2,
  RotateCw,
  Trash2,
  Volume2,
  Waypoints,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useCaption } from '../lib/useCaption'

type PreviewView = 'camera' | 'landmarks'

const viewButtons = [
  { id: 'camera', label: 'Camera', icon: Camera },
  { id: 'landmarks', label: 'Landmarks', icon: Waypoints },
] as const

const cardShadow =
  'shadow-[0_2px_8px_rgba(16,24,40,0.05),0_12px_28px_rgba(16,24,40,0.05)]'

// Dotted landmark positions, roughly where a raised hand would be tracked.
const landmarkDots = [
  { left: '44%', top: '30%' },
  { left: '50%', top: '26%' },
  { left: '56%', top: '31%' },
  { left: '40%', top: '44%' },
  { left: '47%', top: '40%' },
  { left: '54%', top: '45%' },
  { left: '43%', top: '56%' },
  { left: '50%', top: '52%' },
  { left: '47%', top: '64%' },
] as const

function cameraErrorMessage(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
      return 'Camera access was blocked. Allow camera permissions for this site, then try again.'
    }
    if (error.name === 'NotFoundError') {
      return 'No camera was found on this device.'
    }
    if (error.name === 'NotReadableError') {
      return 'The camera is already in use by another app.'
    }
  }
  return 'The camera could not be started.'
}

function CameraFeed({ showLandmarks }: { showLandmarks: boolean }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const [status, setStatus] = useState<'starting' | 'live' | 'error'>('starting')
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let cancelled = false
    const video = videoRef.current

    async function start() {
      setStatus('starting')
      setError('')

      if (!navigator.mediaDevices?.getUserMedia) {
        setStatus('error')
        setError('This browser cannot access a camera.')
        return
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: 'user',
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        })

        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop())
          return
        }

        streamRef.current = stream
        if (video) {
          video.srcObject = stream
          await video.play().catch(() => {})
        }
        if (!cancelled) setStatus('live')
      } catch (cause) {
        if (cancelled) return
        setStatus('error')
        setError(cameraErrorMessage(cause))
      }
    }

    void start()

    return () => {
      cancelled = true
      streamRef.current?.getTracks().forEach((track) => track.stop())
      streamRef.current = null
      if (video) video.srcObject = null
    }
  }, [attempt])

  return (
    <div className="relative aspect-[4/3] min-h-0 overflow-hidden rounded-xl bg-[#eaf0ed] lg:aspect-auto lg:flex-1">
      <video
        ref={videoRef}
        muted
        playsInline
        autoPlay
        aria-label="Live camera preview"
        className={`absolute inset-0 h-full w-full -scale-x-100 object-cover ${
          status === 'live' ? '' : 'invisible'
        }`}
      />

      {status === 'starting' && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 text-muted">
          <Loader2 className="h-9 w-9 animate-spin text-teal" aria-hidden="true" />
          <p className="text-sm font-medium">Starting camera…</p>
        </div>
      )}

      {status === 'error' && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 px-10 text-center">
          <CameraOff className="h-10 w-10 shrink-0 text-muted" aria-hidden="true" />
          <p className="max-w-sm text-sm leading-relaxed text-navy">{error}</p>
          <button
            type="button"
            onClick={() => setAttempt((value) => value + 1)}
            className="inline-flex items-center gap-2 rounded-xl bg-teal-dark px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-teal"
          >
            <RotateCw className="h-4 w-4" aria-hidden="true" />
            Try again
          </button>
        </div>
      )}

      {showLandmarks && status === 'live' && (
        <div className="absolute inset-0" aria-hidden="true">
          {landmarkDots.map((dot) => (
            <span
              key={`${dot.left}-${dot.top}`}
              className="absolute h-2.5 w-2.5 rounded-full bg-teal-dark ring-2 ring-white/70"
              style={{ left: dot.left, top: dot.top }}
            />
          ))}
        </div>
      )}
    </div>
  )
}

/**
 * Sign to text — camera + caption layout from the supplied mockup.
 * The live preview uses getUserMedia; caption text arrives through
 * `useCaption` (see src/lib/useCaption.ts) from the recognition backend.
 *
 * On large screens the page fills the shell without scrolling: the camera
 * preview takes the leftover card height and the caption column stretches.
 */
export function SignToText() {
  const [view, setView] = useState<PreviewView>('camera')
  const { caption, clearCaption } = useCaption()

  function handleSpeak() {
    if (!caption || typeof window.speechSynthesis === 'undefined') return
    window.speechSynthesis.cancel()
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(caption))
  }

  function handleClear() {
    window.speechSynthesis?.cancel()
    clearCaption()
  }

  return (
    <div className="flex h-full min-h-0 flex-col px-4 pb-6 pt-6 sm:px-6 lg:overflow-hidden lg:px-11 lg:pb-6 lg:pt-6">
      <h1 className="shrink-0 text-[34px] font-semibold leading-tight tracking-tight text-navy">
        Sign to text
      </h1>

      <div className="mt-5 grid min-h-0 flex-1 gap-5 lg:mt-5 lg:grid-cols-[1.55fr_1fr]">
        {/* Camera panel */}
        <section
          className={`flex min-h-0 flex-col rounded-3xl border border-line bg-surface p-4 ${cardShadow}`}
          aria-label="Camera"
        >
          <CameraFeed showLandmarks={view === 'landmarks'} />

          <div className="mt-5 flex shrink-0 flex-wrap gap-3">
            {viewButtons.map(({ id, label, icon: Icon }) => {
              const active = view === id
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setView(id)}
                  aria-pressed={active}
                  className={`inline-flex items-center gap-2.5 rounded-xl px-4 py-2.5 text-[15px] font-medium transition-colors ${
                    active
                      ? 'bg-teal-light text-teal-dark'
                      : 'bg-[#f1f3f4] text-navy hover:bg-[#e7eaeb]'
                  }`}
                >
                  <Icon className="h-5 w-5" aria-hidden="true" />
                  {label}
                </button>
              )
            })}
          </div>
        </section>

        {/* Caption panel */}
        <section
          className={`flex min-h-0 flex-col rounded-3xl border border-line bg-surface p-5 ${cardShadow}`}
          aria-label="Caption"
        >
          <h2 className="shrink-0 text-[24px] font-semibold tracking-tight text-navy">
            Caption
          </h2>

          <div
            aria-live="polite"
            className="mt-4 flex min-h-[64px] flex-1 items-center overflow-hidden"
          >
            {caption ? (
              <p className="break-words text-[clamp(3rem,10vh,5.5rem)] font-extrabold leading-[0.95] tracking-tight text-navy">
                {caption}
              </p>
            ) : (
              <p className="text-[22px] font-medium text-muted">
                Waiting for a sign…
              </p>
            )}
          </div>

          <div className="mt-4 shrink-0 border-t border-line" />

          <button
            type="button"
            onClick={handleSpeak}
            disabled={!caption}
            className="mt-4 inline-flex h-[60px] shrink-0 items-center justify-center gap-3 rounded-xl bg-teal-dark text-[20px] font-medium text-white transition-colors hover:bg-teal disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Volume2 className="h-5 w-5" aria-hidden="true" />
            Speak
          </button>

          <button
            type="button"
            onClick={handleClear}
            className="mt-3 inline-flex h-[60px] shrink-0 items-center justify-center gap-3 rounded-xl border border-line bg-surface text-[20px] font-medium text-navy transition-colors hover:bg-canvas"
          >
            <Trash2 className="h-5 w-5" aria-hidden="true" />
            Clear
          </button>
        </section>
      </div>
    </div>
  )
}
