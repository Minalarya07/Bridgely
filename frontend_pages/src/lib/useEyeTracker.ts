import { useCallback, useEffect, useRef, useState } from 'react'

type WebGazerModule = { default: any }

let webgazerPromise: Promise<any> | null = null
function loadWebGazer(): Promise<any> {
  if (!webgazerPromise) {
    webgazerPromise = import('webgazer').then((module: WebGazerModule) => module.default)
  }
  return webgazerPromise
}

export type EyeTrackerStatus =
  | 'idle'
  | 'starting'
  | 'calibrating'
  | 'tracking'
  | 'error'

export type GazePoint = { x: number; y: number }

/**
 * Wraps WebGazer.js in a React-friendly lifecycle. WebGazer is loaded on
 * demand so the rest of the app does not pay its bundle cost until eye
 * tracking is actually requested.
 */
export function useEyeTracker() {
  const [status, setStatus] = useState<EyeTrackerStatus>('idle')
  const [error, setError] = useState('')
  const [gaze, setGaze] = useState<GazePoint | null>(null)
  const startedRef = useRef(false)
  const startingRef = useRef(false)
  const gazeRef = useRef<GazePoint | null>(null)
  const faceSeenRef = useRef(0)
  const webgazerRef = useRef<any>(null)

  const start = useCallback(
    async (
      initialStatus: 'calibrating' | 'tracking' = 'tracking',
      options: { preview?: boolean; fresh?: boolean } = {},
    ) => {
    if (startedRef.current || startingRef.current) return
    startingRef.current = true
    setStatus('starting')
    setError('')

    try {
      const webgazer = await loadWebGazer()
      webgazerRef.current = webgazer

      // WebGazer stores calibration samples in the browser so they remain
      // available after the dedicated calibration page is left.
      webgazer.saveDataAcrossSessions(true)
      webgazer.applyKalmanFilter(true)
      webgazer.showVideoPreview(false)
      webgazer.showVideo(false)
      webgazer.showFaceOverlay(false)
      webgazer.showFaceFeedbackBox(false)
      webgazer.showPredictionPoints(false)
      webgazer.params.showGazeDot = false
      webgazer.params.videoViewerWidth = 240
      webgazer.params.videoViewerHeight = 180

      webgazer.setGazeListener((data: any) => {
        if (data && Number.isFinite(data.x) && Number.isFinite(data.y)) {
          const point = { x: data.x, y: data.y }
          gazeRef.current = point
          setGaze(point)
        } else {
          gazeRef.current = null
        }
      })

      await webgazer.begin()
      startedRef.current = true
      startingRef.current = false
      installFaceDetector(webgazer, faceSeenRef)

      // Old calibration samples (from earlier attempts) would otherwise be
      // mixed into the new model and skew every prediction.
      if (options.fresh) {
        webgazer.clearData()
      }

      if (options.preview) {
        const container = document.getElementById('webgazerVideoContainer')
        const host = document.getElementById('eye-tracker-preview-host')
        if (container && host) {
          container.style.position = 'relative'
          container.style.top = 'auto'
          container.style.left = 'auto'
          container.style.width = '100%'
          container.style.height = '100%'
          host.appendChild(container)
        }
        webgazer.showVideo(true)
      }

      setStatus(initialStatus)
    } catch (cause) {
      startingRef.current = false
      console.error('Eye tracker failed to start:', cause)
      const message =
        cause instanceof Error
          ? cause.message
          : typeof cause === 'string'
            ? cause
            : 'Unknown error'
      setError(
        `Eye tracking could not start: ${message}. Allow camera access and reload the page if needed.`,
      )
      setStatus('error')
    }
    },
    [],
  )

  const stop = useCallback(() => {
    if (!startedRef.current || !webgazerRef.current) return
    const webgazer = webgazerRef.current
    try {
      webgazer.clearGazeListener()
      webgazer.pause()
      webgazer.end()
    } catch {
      // WebGazer throws if elements were already removed; ignore.
    }
    startedRef.current = false
    webgazerRef.current = null
    setGaze(null)
    setStatus('idle')
  }, [])

  const recordCalibration = useCallback((x: number, y: number) => {
    const webgazer = webgazerRef.current
    if (!webgazer) return
    try {
      webgazer.recordScreenPosition(x, y, 'click')
    } catch {
      // Ignore transient tracking errors.
    }
  }, [])

  // Face detection is independent of gaze predictions, which only exist once
  // the model has been trained, so calibration needs its own signal.
  const hasFace = useCallback(
    () => performance.now() - faceSeenRef.current < 400,
    [],
  )

  const clearCalibration = useCallback(() => {
    const webgazer = webgazerRef.current
    if (!webgazer) return
    try {
      webgazer.clearData()
    } catch {
      // Nothing to clear if tracking was never started.
    }
  }, [])

  const finishCalibration = useCallback(() => {
    setStatus('tracking')
  }, [])

  useEffect(() => {
    return () => {
      if (startedRef.current && webgazerRef.current) {
        try {
          webgazerRef.current.clearGazeListener()
          webgazerRef.current.end()
        } catch {
          // Ignore cleanup errors.
        }
        startedRef.current = false
        webgazerRef.current = null
      }
    }
  }, [])

  return {
    status,
    error,
    gaze,
    gazeRef,
    start,
    stop,
    recordCalibration,
    clearCalibration,
    finishCalibration,
    hasFace,
  }
}

/**
 * WebGazer does not expose whether a face is currently detected. Wrap the
 * tracker's detection call once and record the time of each successful frame.
 */
function installFaceDetector(
  webgazer: any,
  faceSeenRef: { current: number },
) {
  const tracker = webgazer.getTracker()
  if (!tracker || tracker.__bridgelyWrapped) return
  const original = tracker.getEyePatches.bind(tracker)
  tracker.getEyePatches = async (...args: unknown[]) => {
    const result = await original(...args)
    if (result) faceSeenRef.current = performance.now()
    return result
  }
  tracker.__bridgelyWrapped = true
}
