import { Delete, Eye, RotateCcw } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import {
  fetchWordSuggestions,
  getWordSuggestions,
} from '../lib/wordSuggestions'
import { useEyeTracker, type GazePoint } from '../lib/useEyeTracker'
import { hasEyeCalibration } from './EyeCalibration'
import { useNavigate } from 'react-router-dom'

const keyboardRows = [
  ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
  ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L'],
  ['Z', 'X', 'C', 'V', 'B', 'N', 'M'],
]

const DWELL_MS = 1100
const COOLDOWN_MS = 900

export function GazeKeyboard() {
  const [value, setValue] = useState('HEL')
  const [activeKey, setActiveKey] = useState('H')
  const [suggestions, setSuggestions] = useState(() => getWordSuggestions(value))
  const navigate = useNavigate()
  const [trackingEnabled, setTrackingEnabled] = useState(false)
  const [dwellProgress, setDwellProgress] = useState(0)
  const [hoveredKey, setHoveredKey] = useState<string | null>(null)
  const [gazeCursor, setGazeCursor] = useState<GazePoint | null>(null)

  const eyeTracker = useEyeTracker()
  const dwellStartRef = useRef<number | null>(null)
  const hoveredRef = useRef<string | null>(null)
  const lastSelectedRef = useRef(0)
  const keyRefs = useRef<Map<string, HTMLElement>>(new Map())

  // Word suggestions (Gemini + local fallback).
  useEffect(() => {
    const controller = new AbortController()
    const fallback = getWordSuggestions(value)
    setSuggestions(fallback)

    const timer = window.setTimeout(() => {
      void fetchWordSuggestions(value, 3, controller.signal)
        .then((remoteSuggestions) => {
          if (!controller.signal.aborted && remoteSuggestions.length) {
            setSuggestions(remoteSuggestions)
          }
        })
        .catch(() => {
          // The local frequency list remains visible if the network is down.
        })
    }, 180)

    return () => {
      window.clearTimeout(timer)
      controller.abort()
    }
  }, [value])

  // Start/stop eye tracking when toggled.
  useEffect(() => {
    if (trackingEnabled) {
      void eyeTracker.start('tracking')
    } else {
      eyeTracker.stop()
      setHoveredKey(null)
      setDwellProgress(0)
      dwellStartRef.current = null
      hoveredRef.current = null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [trackingEnabled])

  // Cleanup on unmount.
  useEffect(() => {
    return () => {
      eyeTracker.stop()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const choose = useCallback((key: string) => {
    setActiveKey(key)
    if (key === 'space') {
      setValue((current) => `${current} `)
    } else if (key === 'backspace') {
      setValue((current) => current.slice(0, -1))
    } else {
      setValue((current) => `${current}${key}`)
    }
    setDwellProgress(0)
    dwellStartRef.current = null
  }, [])

  const reset = useCallback(() => {
    setValue('')
    setActiveKey('')
    setDwellProgress(0)
    dwellStartRef.current = null
  }, [])

  const chooseSuggestion = useCallback((suggestion: string) => {
    if (/\s$/.test(value)) {
      setValue(`${value}${suggestion} `)
    } else {
      const lastSpace = value.lastIndexOf(' ')
      const sentenceStart = lastSpace === -1 ? '' : value.slice(0, lastSpace + 1)
      setValue(`${sentenceStart}${suggestion} `)
    }
    setActiveKey('')
    setDwellProgress(0)
    dwellStartRef.current = null
  }, [value])

  // Find which key (if any) is under the current gaze point.
  const keyUnderGaze = useCallback((point: GazePoint | null): string | null => {
    if (!point) return null
    for (const [key, element] of keyRefs.current.entries()) {
      const rect = element.getBoundingClientRect()
      // Add a small tolerance so gaze jitter near edges still counts.
      const pad = 10
      if (
        point.x >= rect.left - pad &&
        point.x <= rect.right + pad &&
        point.y >= rect.top - pad &&
        point.y <= rect.bottom + pad
      ) {
        return key
      }
    }
    return null
  }, [])

  // Dwell selection logic driven by gaze updates.
  useEffect(() => {
    if (eyeTracker.status !== 'tracking') {
      setGazeCursor(eyeTracker.gaze)
      return
    }

    const point = eyeTracker.gaze
    setGazeCursor(point)

    const key = keyUnderGaze(point)
    const now = performance.now()

    if (key !== hoveredRef.current) {
      hoveredRef.current = key
      setHoveredKey(key)
      dwellStartRef.current = now
      setDwellProgress(0)
      return
    }

    if (!key || dwellStartRef.current === null) return

    const elapsed = now - dwellStartRef.current
    const progress = Math.min(100, (elapsed / DWELL_MS) * 100)
    setDwellProgress(progress)

    if (elapsed >= DWELL_MS && now - lastSelectedRef.current >= COOLDOWN_MS) {
      lastSelectedRef.current = now
      dwellStartRef.current = now
      setDwellProgress(0)
      choose(key)
    }
  }, [eyeTracker.gaze, eyeTracker.status, keyUnderGaze, choose])


  return (
    <div className="flex h-full min-h-0 flex-col px-4 pb-6 pt-6 sm:px-6 lg:overflow-hidden lg:px-11 lg:pb-6 lg:pt-6">
      <div className="flex shrink-0 items-center justify-between gap-4">
        <h1 className="text-[34px] font-semibold leading-tight tracking-tight text-navy">
          Eye keyboard
        </h1>
        <button
          type="button"
          onClick={() => {
            if (!hasEyeCalibration()) {
              navigate('/gaze/calibrate')
              return
            }
            setTrackingEnabled((value) => !value)
          }}
          className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-[15px] font-medium transition-colors ${
            trackingEnabled
              ? 'bg-teal-dark text-white hover:bg-teal'
              : 'bg-[#f1f3f4] text-navy hover:bg-[#e7eaeb]'
          }`}
        >
          <Eye className="h-5 w-5" aria-hidden="true" />
          {trackingEnabled ? 'Eye tracking on' : hasEyeCalibration() ? 'Enable eye tracking' : 'Calibrate eye tracking'}
        </button>
      </div>

      <div className="mt-5 flex min-h-0 flex-1 flex-col">
        <div className="flex h-[86px] shrink-0 items-center rounded-2xl border border-line bg-surface px-7 text-[38px] font-semibold tracking-tight text-navy shadow-sm">
          <span className="truncate">
            {value || <span className="text-muted">Start typing…</span>}
          </span>
          <button
            type="button"
            onClick={reset}
            aria-label="Clear keyboard text"
            className="ml-auto rounded-full p-2 text-muted hover:bg-canvas hover:text-navy"
          >
            <RotateCcw className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-4 flex shrink-0 gap-3">
          {suggestions.map((suggestion) => (
            <button
              key={suggestion}
              type="button"
              onClick={() => chooseSuggestion(suggestion)}
              className="rounded-xl border border-line bg-surface px-8 py-3 text-[20px] font-semibold text-navy shadow-sm transition-colors hover:border-teal hover:bg-teal-light"
            >
              {suggestion}
            </button>
          ))}
        </div>

        <section className="mt-5 flex min-h-0 flex-1 flex-col justify-center rounded-3xl border border-line bg-surface px-5 py-5 shadow-[0_2px_8px_rgba(16,24,40,0.05),0_12px_28px_rgba(16,24,40,0.05)]">
          <div className="mx-auto flex w-full max-w-5xl flex-col gap-3">
            {keyboardRows.map((row) => (
              <div key={row.join('')} className="flex justify-center gap-3">
                {row.map((letter) => (
                  <button
                    key={letter}
                    ref={(element) => {
                      if (element) keyRefs.current.set(letter, element)
                      else keyRefs.current.delete(letter)
                    }}
                    data-key={letter}
                    type="button"
                    onClick={() => choose(letter)}
                    onMouseEnter={() => setActiveKey(letter)}
                    className={`relative flex h-[60px] min-w-0 flex-1 items-center justify-center overflow-hidden rounded-xl border text-[25px] font-semibold text-navy transition-colors ${
                      activeKey === letter || hoveredKey === letter
                        ? 'border-teal bg-teal-dark text-white shadow-md'
                        : 'border-[#d2d6d5] bg-white hover:border-teal hover:bg-teal-light'
                    }`}
                  >
                    {letter}
                    {hoveredKey === letter && (
                      <span
                        className="pointer-events-none absolute inset-y-0 left-0 bg-white/30"
                        style={{ width: `${dwellProgress}%` }}
                        aria-hidden="true"
                      />
                    )}
                  </button>
                ))}
              </div>
            ))}
          </div>

          <div className="mx-auto mt-4 flex w-full max-w-5xl gap-3">
            <button
              ref={(element) => {
                if (element) keyRefs.current.set('space', element)
                else keyRefs.current.delete('space')
              }}
              data-key="space"
              type="button"
              onClick={() => choose('space')}
              className={`flex h-14 flex-1 items-center justify-center rounded-xl border text-[20px] font-medium text-navy transition-colors ${
                hoveredKey === 'space'
                  ? 'border-teal bg-teal-dark text-white'
                  : 'border-[#d2d6d5] bg-white hover:border-teal hover:bg-teal-light'
              }`}
            >
              space
              {hoveredKey === 'space' && (
                <span
                  className="pointer-events-none absolute inset-y-0 left-0 bg-white/30"
                  style={{ width: `${dwellProgress}%` }}
                  aria-hidden="true"
                />
              )}
            </button>
            <button
              ref={(element) => {
                if (element) keyRefs.current.set('backspace', element)
                else keyRefs.current.delete('backspace')
              }}
              data-key="backspace"
              type="button"
              onClick={() => choose('backspace')}
              aria-label="Backspace"
              className={`flex h-14 w-16 items-center justify-center rounded-xl border text-navy transition-colors ${
                hoveredKey === 'backspace'
                  ? 'border-teal bg-teal-dark text-white'
                  : 'border-[#d2d6d5] bg-white hover:border-teal hover:bg-teal-light'
              }`}
            >
              <Delete className="h-6 w-6" />
            </button>
          </div>
        </section>

        <div className="mt-4 flex shrink-0 items-center gap-4 text-[16px] text-muted">
          <span>Dwell</span>
          <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#d9dcdb]">
            <div
              className="h-full rounded-full bg-teal-dark transition-[width]"
              style={{ width: `${eyeTracker.status === 'tracking' ? dwellProgress : 0}%` }}
            />
          </div>
          <span className="inline-flex items-center gap-2 text-navy">
            <Eye className="h-5 w-5 text-teal-dark" />
            {eyeTracker.status === 'tracking'
              ? hoveredKey || 'Ready'
              : eyeTracker.status === 'calibrating'
                ? 'Calibrate'
                : eyeTracker.status === 'starting'
                  ? 'Starting…'
                  : 'Off'}
          </span>
        </div>

      </div>

      {/* Gaze cursor */}
      {trackingEnabled && gazeCursor && eyeTracker.status === 'tracking' && (
        <div
          className="pointer-events-none fixed z-50 h-6 w-6 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-teal-dark bg-teal/40 shadow-[0_0_0_4px_rgba(46,158,147,0.15)]"
          style={{ left: `${gazeCursor.x}px`, top: `${gazeCursor.y}px` }}
          aria-hidden="true"
        />
      )}
    </div>
  )
}
