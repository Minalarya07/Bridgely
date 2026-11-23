import { Check, Eye, Loader2, RotateCcw } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { useEyeTracker } from '../lib/useEyeTracker'

type Point = { x: number; y: number }

// 3 x 3 grid kept away from the edges and the top instruction card.
const CALIBRATION_POINTS: Point[] = [
  { x: 0.1, y: 0.2 },
  { x: 0.5, y: 0.2 },
  { x: 0.9, y: 0.2 },
  { x: 0.1, y: 0.5 },
  { x: 0.5, y: 0.5 },
  { x: 0.9, y: 0.5 },
  { x: 0.1, y: 0.8 },
  { x: 0.5, y: 0.8 },
  { x: 0.9, y: 0.8 },
]

const VALIDATION_POINTS: Point[] = [
  { x: 0.5, y: 0.5 },
  { x: 0.25, y: 0.35 },
  { x: 0.75, y: 0.35 },
  { x: 0.25, y: 0.65 },
  { x: 0.75, y: 0.65 },
]

const SETTLE_MS = 700
const SAMPLE_MS = 1600
const TICK_MS = 50
const ACCEPTABLE_ERROR_RATIO = 0.12
const RING_LENGTH = 2 * Math.PI * 22
const CALIBRATION_KEY = 'bridgely.eyeCalibration.v3'

export function hasEyeCalibration() {
  return window.localStorage.getItem(CALIBRATION_KEY) === 'complete'
}

type Phase = 'intro' | 'starting' | 'calibrating' | 'validating' | 'result'

export function EyeCalibration() {
  const navigate = useNavigate()
  const tracker = useEyeTracker()
  const {
    gazeRef,
    recordCalibration,
    clearCalibration,
    hasFace,
    start,
    stop,
    status,
    error,
  } = tracker
  const [phase, setPhase] = useState<Phase>('intro')
  const [index, setIndex] = useState(0)
  const [attempt, setAttempt] = useState(0)
  const [progress, setProgress] = useState(0)
  const [faceVisible, setFaceVisible] = useState(true)
  const [errors, setErrors] = useState<number[]>([])

  useEffect(() => {
    if (phase === 'starting' && status === 'calibrating') {
      setIndex(0)
      setAttempt(0)
      setPhase('calibrating')
    }
  }, [phase, status])

  useEffect(() => {
    if (phase !== 'calibrating' && phase !== 'validating') return

    const isValidation = phase === 'validating'
    const list = isValidation ? VALIDATION_POINTS : CALIBRATION_POINTS
    const target = list[index]
    const tx = target.x * window.innerWidth
    const ty = target.y * window.innerHeight

    let elapsed = 0
    let samples = 0
    let errorSum = 0
    setProgress(0)

    const id = window.setInterval(() => {
      elapsed += TICK_MS
      if (elapsed <= SETTLE_MS) return

      const sampling = elapsed - SETTLE_MS
      setProgress(Math.min(1, sampling / SAMPLE_MS))

      const face = hasFace()
      setFaceVisible(face)
      const gaze = gazeRef.current
      if (isValidation) {
        if (gaze) {
          samples += 1
          errorSum += Math.hypot(gaze.x - tx, gaze.y - ty)
        }
      } else if (face) {
        samples += 1
        recordCalibration(tx, ty)
      }

      if (sampling < SAMPLE_MS) return
      window.clearInterval(id)

      if (samples === 0) {
        setAttempt((value) => value + 1)
        return
      }

      if (isValidation) {
        setErrors((previous) => [...previous, errorSum / samples])
        if (index + 1 < VALIDATION_POINTS.length) {
          setIndex(index + 1)
        } else {
          setPhase('result')
        }
      } else if (index + 1 < CALIBRATION_POINTS.length) {
        setIndex(index + 1)
      } else {
        setErrors([])
        setIndex(0)
        setPhase('validating')
      }
    }, TICK_MS)

    return () => window.clearInterval(id)
  }, [phase, index, attempt, gazeRef, hasFace, recordCalibration])

  function beginCalibration() {
    setErrors([])
    setPhase('starting')
    void start('calibrating', { preview: true, fresh: true })
  }

  function recalibrate() {
    clearCalibration()
    setErrors([])
    setIndex(0)
    setAttempt(0)
    setPhase('calibrating')
  }

  function finish() {
    window.localStorage.setItem(CALIBRATION_KEY, 'complete')
    stop()
    navigate('/gaze')
  }

  function leave() {
    stop()
    navigate('/')
  }

  const points =
    phase === 'validating' ? VALIDATION_POINTS : CALIBRATION_POINTS
  const averageError =
    errors.length > 0
      ? errors.reduce((sum, value) => sum + value, 0) / errors.length
      : 0
  const threshold = Math.round(
    Math.min(window.innerWidth, window.innerHeight) * ACCEPTABLE_ERROR_RATIO,
  )
  const passed = averageError <= threshold

  const showPoints = phase === 'calibrating' || phase === 'validating'

  return (
    <div className="relative h-dvh w-full overflow-hidden bg-canvas">
      {phase !== 'intro' && (
        <div className="absolute right-6 top-6 z-30 h-[150px] w-[200px] overflow-hidden rounded-2xl border border-line bg-black shadow-md">
          <div id="eye-tracker-preview-host" className="h-full w-full" />
        </div>
      )}

      {showPoints && (
        <div className="absolute left-1/2 top-6 z-20 w-[min(520px,calc(100vw-500px))] -translate-x-1/2 rounded-2xl border border-line bg-surface px-6 py-4 text-center shadow-sm">
          <p className="text-sm font-medium text-teal-dark">
            {phase === 'calibrating'
              ? `Calibration · point ${index + 1} of ${CALIBRATION_POINTS.length}`
              : `Accuracy check · point ${index + 1} of ${VALIDATION_POINTS.length}`}
          </p>
          <p className="mt-1 text-[17px] font-semibold text-navy">
            {phase === 'calibrating'
              ? 'Look at the dot until the ring fills'
              : 'Look at the dot. We are measuring how accurate tracking is.'}
          </p>
          {!faceVisible && (
            <p className="mt-1 text-sm text-red-600">
              Face not found. Sit centered in front of the camera and keep your head still.
            </p>
          )}
        </div>
      )}

      {showPoints &&
        points.map((point, i) => {
          const done = i < index
          const active = i === index
          return (
            <div
              key={`${phase}-${point.x}-${point.y}`}
              className="absolute z-10 -translate-x-1/2 -translate-y-1/2"
              style={{ left: `${point.x * 100}%`, top: `${point.y * 100}%` }}
            >
              {active ? (
                <div className="relative h-12 w-12">
                  <svg viewBox="0 0 48 48" className="absolute inset-0 h-12 w-12 -rotate-90" aria-hidden="true">
                    <circle cx="24" cy="24" r="22" fill="white" stroke="#d7efeb" strokeWidth="4" />
                    <circle
                      cx="24"
                      cy="24"
                      r="22"
                      fill="none"
                      stroke="#1f8a80"
                      strokeWidth="4"
                      strokeLinecap="round"
                      strokeDasharray={RING_LENGTH}
                      strokeDashoffset={RING_LENGTH * (1 - progress)}
                    />
                  </svg>
                  <span className="absolute left-1/2 top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full bg-teal-dark" />
                </div>
              ) : done ? (
                <div className="flex h-7 w-7 items-center justify-center rounded-full bg-teal-dark">
                  <Check className="h-4 w-4 text-white" aria-hidden="true" />
                </div>
              ) : (
                <div className="h-5 w-5 rounded-full border-2 border-[#9dd9d2] bg-white" />
              )}
            </div>
          )
        })}

      {phase === 'intro' && (
        <div className="absolute left-1/2 top-1/2 z-20 w-[min(560px,90vw)] -translate-x-1/2 -translate-y-1/2 rounded-3xl border border-line bg-surface p-8 text-center shadow-[0_2px_8px_rgba(16,24,40,0.05),0_12px_28px_rgba(16,24,40,0.05)]">
          <Eye className="mx-auto h-10 w-10 text-teal-dark" aria-hidden="true" />
          <h1 className="mt-4 text-[28px] font-semibold tracking-tight text-navy">
            Eye tracking needs calibration
          </h1>
          <ul className="mt-5 space-y-2 text-left text-[16px] text-muted">
            <li>• Sit about an arm's length from the screen, centered on the camera.</li>
            <li>• Keep your head still. Only move your eyes.</li>
            <li>• Look at each dot until its ring fills. This takes about 20 seconds.</li>
          </ul>
          <button
            type="button"
            onClick={beginCalibration}
            className="mt-7 inline-flex h-[56px] items-center justify-center rounded-xl bg-teal-dark px-8 text-[18px] font-medium text-white transition-colors hover:bg-teal"
          >
            Start calibration
          </button>
        </div>
      )}

      {phase === 'starting' && status !== 'error' && (
        <div className="absolute left-1/2 top-1/2 z-20 flex -translate-x-1/2 -translate-y-1/2 items-center gap-3 rounded-xl bg-surface px-5 py-3 text-[16px] font-medium text-navy shadow-lg">
          <Loader2 className="h-5 w-5 animate-spin text-teal-dark" aria-hidden="true" />
          Starting camera…
        </div>
      )}

      {status === 'error' && (
        <div className="absolute left-1/2 top-1/2 z-20 w-[min(480px,90vw)] -translate-x-1/2 -translate-y-1/2 rounded-3xl border border-line bg-surface p-8 text-center shadow-sm">
          <p className="text-[20px] font-semibold text-navy">Eye tracker could not start</p>
          <p className="mt-2 text-sm text-muted">{error}</p>
          <button
            type="button"
            onClick={beginCalibration}
            className="mt-5 rounded-xl bg-teal-dark px-5 py-2.5 text-sm font-medium text-white hover:bg-teal"
          >
            Try again
          </button>
        </div>
      )}

      {phase === 'result' && (
        <div className="absolute left-1/2 top-1/2 z-20 w-[min(560px,90vw)] -translate-x-1/2 -translate-y-1/2 rounded-3xl border border-line bg-surface p-8 text-center shadow-[0_2px_8px_rgba(16,24,40,0.05),0_12px_28px_rgba(16,24,40,0.05)]">
          <p className="text-sm font-medium text-teal-dark">Calibration complete</p>
          <h2 className="mt-2 text-[26px] font-semibold tracking-tight text-navy">
            {passed ? 'Tracking looks good' : 'Tracking is still rough'}
          </h2>
          <p className="mt-3 text-[16px] text-muted">
            Average error {Math.round(averageError)} px (target under {threshold} px).
            {passed
              ? ' You can continue to the keyboard.'
              : ' Recalibrate with your head still and the room well lit for better results.'}
          </p>
        </div>
      )}

      <div className="absolute bottom-6 left-6 right-6 z-30 flex items-center justify-between">
        {phase === 'intro' || phase === 'starting' ? (
          <button type="button" onClick={leave} className="inline-flex items-center gap-2 text-sm font-medium text-muted hover:text-navy">
            Back
          </button>
        ) : phase === 'result' ? (
          <button type="button" onClick={recalibrate} className="inline-flex items-center gap-2 text-sm font-medium text-muted hover:text-navy">
            <RotateCcw className="h-4 w-4" aria-hidden="true" /> Recalibrate
          </button>
        ) : (
          <button type="button" onClick={leave} className="inline-flex items-center gap-2 text-sm font-medium text-muted hover:text-navy">
            Cancel
          </button>
        )}

        {phase === 'result' && (
          <button
            type="button"
            onClick={finish}
            className="rounded-xl bg-teal-dark px-6 py-3 text-sm font-semibold text-white transition-colors hover:bg-teal"
          >
            Continue to keyboard
          </button>
        )}
      </div>
    </div>
  )
}
