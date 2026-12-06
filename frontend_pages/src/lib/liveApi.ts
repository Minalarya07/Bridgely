/**
 * Typed client for the local sign-to-text backend (sign_project/api).
 *
 * The base URL comes from VITE_LIVE_API_URL and defaults to
 * http://localhost:8000. An absolute URL is required on purpose: the Vite
 * dev proxy sends relative /api/* to the text-to-sign service on :8001.
 */
export const LIVE_API_BASE = (
  import.meta.env.VITE_LIVE_API_URL ?? 'http://localhost:8000'
).replace(/\/$/, '')

export type LiveTop3Entry = [word: string, probability: number]

export type LiveState = {
  status: string
  fps: number
  voice_on: boolean
  latest_word: string
  latest_confidence: number
  top3: LiveTop3Entry[]
  raw_words: string[]
  sentence: string
  history: string[]
  updated_at: number
  /** Added by GET /api/state; true only when the snapshot is fresh. */
  running?: boolean
}

export type StartResult = {
  started: boolean
  reason?: string
}

export type StopResult = {
  stopped: boolean
  reason?: string
}

async function liveErrorMessage(response: Response) {
  try {
    const body = (await response.json()) as { detail?: string }
    return body.detail ?? `Request failed (${response.status})`
  } catch {
    return `Request failed (${response.status})`
  }
}

async function liveRequest<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${LIVE_API_BASE}${path}`, init)
  } catch {
    throw new Error(`Live backend unreachable at ${LIVE_API_BASE}`)
  }
  if (!response.ok) throw new Error(await liveErrorMessage(response))
  return (await response.json()) as T
}

/** Latest snapshot from live_app.py (includes the `running` flag). */
export function getLiveState(): Promise<LiveState> {
  return liveRequest<LiveState>('/api/state')
}

/** Voice on/off: the live app polls command.json about once a second. */
export async function setVoice(on: boolean): Promise<void> {
  await liveRequest<unknown>('/api/voice', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ on }),
  })
}

/** Start live_app.py on the backend (no-op when already running). */
export function startLiveApp(): Promise<StartResult> {
  return liveRequest<StartResult>('/api/start', { method: 'POST' })
}

/** Stop the backend's live_app.py process (no-op when idle). */
export function stopLiveApp(): Promise<StopResult> {
  return liveRequest<StopResult>('/api/stop', { method: 'POST' })
}
