import { useEffect, useState } from 'react'
import { getLiveState } from './liveApi'
import type { LiveState } from './liveApi'

/**
 * Polls GET /api/state for the live sign-to-text snapshot.
 *
 * Returns `{ state, running, error }`: `running` is true only when the
 * latest poll succeeded and the backend reports a fresh snapshot; a failed
 * request always counts as not running. `error` carries the fetch failure
 * message (null while healthy). The interval is cleared on unmount.
 */
const FALLBACK_STALE_AFTER_SECONDS = 3.5

export function useLiveState(pollMs = 500) {
  const [state, setState] = useState<LiveState | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false

    async function poll() {
      try {
        const next = await getLiveState()
        if (!cancelled) {
          setState(next)
          setError(null)
        }
      } catch (cause) {
        if (!cancelled) {
          setError(
            cause instanceof Error ? cause.message : 'Live request failed',
          )
        }
      }
    }

    void poll()
    const id = window.setInterval(() => {
      void poll()
    }, pollMs)
    return () => {
      cancelled = true
      window.clearInterval(id)
    }
  }, [pollMs])

  const running =
    error === null &&
    state !== null &&
    (typeof state.running === 'boolean'
      ? state.running
      : Date.now() / 1000 - state.updated_at <= FALLBACK_STALE_AFTER_SECONDS)

  return { state, running, error }
}
