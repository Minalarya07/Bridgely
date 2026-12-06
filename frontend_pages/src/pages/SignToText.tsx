import { Camera, Loader2, Play, Square, Volume2, VolumeX } from 'lucide-react'
import { useState } from 'react'
import { LIVE_API_BASE, setVoice, startLiveApp, stopLiveApp } from '../lib/liveApi'
import { useLiveState } from '../lib/useLiveState'

const cardShadow =
  'shadow-[0_2px_8px_rgba(16,24,40,0.05),0_12px_28px_rgba(16,24,40,0.05)]'

/**
 * Sign to text — live captions from the recognition backend.
 *
 * This page never opens the webcam. live_app.py owns the camera and opens its
 * own window, so the page polls GET /api/state every 500 ms and mirrors the
 * snapshot. A stale snapshot or a failed request says so instead of showing a
 * frozen caption.
 */
export function SignToText() {
  const { state: live, running: liveRunning, error: liveError } =
    useLiveState()
  const [controlBusy, setControlBusy] = useState<string | null>(null)
  const [controlError, setControlError] = useState<string | null>(null)

  const sentence = liveRunning ? (live?.sentence ?? '') : ''
  const top3 = liveRunning ? (live?.top3 ?? []) : []
  const history = liveRunning ? (live?.history ?? []).slice(-8) : []
  const voiceOn = live?.voice_on === true

  async function runControl(label: string, action: () => Promise<unknown>) {
    setControlBusy(label)
    setControlError(null)
    try {
      await action()
    } catch (cause) {
      setControlError(
        cause instanceof Error ? cause.message : `${label} failed`,
      )
    } finally {
      setControlBusy(null)
    }
  }

  function handleSpeak() {
    if (!sentence || typeof window.speechSynthesis === 'undefined') return
    window.speechSynthesis.cancel()
    window.speechSynthesis.speak(new SpeechSynthesisUtterance(sentence))
  }

  return (
    <div className="flex h-full min-h-0 flex-col px-4 pb-6 pt-6 sm:px-6 lg:overflow-hidden lg:px-11 lg:pb-6 lg:pt-6">
      <h1 className="shrink-0 text-[34px] font-semibold leading-tight tracking-tight text-navy">
        Sign to text
      </h1>

      <div className="mt-5 grid min-h-0 flex-1 gap-5 lg:mt-5 lg:grid-cols-[1.55fr_1fr]">
        {/* The page deliberately does not open the webcam. */}
        <section
          className={`flex min-h-0 flex-col rounded-3xl border border-line bg-surface p-4 ${cardShadow}`}
          aria-label="Camera"
        >
          <div className="relative flex aspect-[4/3] min-h-0 flex-col items-center justify-center gap-4 overflow-hidden rounded-xl bg-[#eaf0ed] px-8 text-center lg:aspect-auto lg:flex-1">
            <span className="inline-flex h-16 w-16 items-center justify-center rounded-full bg-navy text-white">
              <Camera className="h-8 w-8" aria-hidden="true" />
            </span>
            <p className="text-lg font-medium text-navy">
              Camera view opens in a separate window.
            </p>
            <p className="max-w-sm text-sm leading-relaxed text-muted">
              Press Start to launch recognition. The ASL window owns the webcam
              and this page mirrors its live captions.
            </p>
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
            {liveRunning ? (
              sentence ? (
                <p className="break-words text-[clamp(3rem,10vh,5.5rem)] font-extrabold leading-[0.95] tracking-tight text-navy">
                  {sentence}
                </p>
              ) : (
                <p className="text-[22px] font-medium text-muted">
                  Waiting for a sign…
                </p>
              )
            ) : (
              <p className="text-[22px] font-medium text-muted">
                Live app not running
                {liveError
                  ? ' — backend unreachable.'
                  : ' — press Start below.'}
              </p>
            )}
          </div>

          <div className="mt-4 shrink-0 border-t border-line" />

          {/* Live backend status, details and controls */}
          <div className="mt-4 shrink-0" aria-live="polite">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm">
              <span
                aria-hidden="true"
                className={`inline-block h-2.5 w-2.5 rounded-full ${
                  liveRunning ? 'bg-ready' : 'bg-[#d64545]'
                }`}
              />
              {liveError ? (
                <span className="font-medium text-navy">
                  Live app not running · backend unreachable
                </span>
              ) : !liveRunning ? (
                <span className="font-medium text-navy">
                  Live app not running
                </span>
              ) : (
                <span className="font-medium text-navy">
                  Live · {live?.status} · {(live?.fps ?? 0).toFixed(1)} fps ·
                  voice {voiceOn ? 'on' : 'off'}
                </span>
              )}
            </div>

            {liveError && (
              <p className="mt-1 text-xs leading-relaxed text-muted">
                {liveError} Is the API running at {LIVE_API_BASE}?
              </p>
            )}

            {liveRunning && live && (
              <div className="mt-3 space-y-2">
                <p className="text-sm text-navy">
                  Latest:{' '}
                  <span className="font-semibold">
                    {live.latest_word || '—'}
                  </span>{' '}
                  <span className="text-muted">
                    ({(live.latest_confidence ?? 0).toFixed(2)})
                  </span>
                </p>

                {top3.length > 0 && (
                  <div className="space-y-1">
                    {top3.map(([word, prob]) => (
                      <div
                        key={word}
                        className="flex items-center gap-2 text-xs"
                      >
                        <span className="w-20 shrink-0 truncate font-medium text-navy">
                          {word}
                        </span>
                        <div className="h-2 min-w-0 flex-1 overflow-hidden rounded-full bg-[#edf1f0]">
                          <div
                            className="h-2 rounded-full bg-teal-dark"
                            style={{
                              width: `${Math.round(prob * 100)}%`,
                            }}
                          />
                        </div>
                        <span className="w-9 shrink-0 text-right text-muted">
                          {prob.toFixed(2)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}

                {history.length > 0 && (
                  <div>
                    <p className="text-xs font-medium text-muted">
                      Recent sentences
                    </p>
                    <ul className="mt-1 max-h-24 space-y-0.5 overflow-y-auto text-sm text-muted">
                      {[...history].reverse().map((line, index) => (
                        <li
                          key={`${history.length - index}-${line}`}
                          className="truncate"
                        >
                          {line}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}

            <div className="mt-3 flex flex-wrap gap-2">
              <button
                type="button"
                disabled={liveRunning || controlBusy !== null}
                onClick={() => void runControl('start', startLiveApp)}
                className="inline-flex items-center gap-2 rounded-xl bg-teal-dark px-4 py-2.5 text-[15px] font-medium text-white transition-colors hover:bg-teal disabled:cursor-not-allowed disabled:opacity-40"
              >
                {controlBusy === 'start' ? (
                  <Loader2
                    className="h-4 w-4 animate-spin"
                    aria-hidden="true"
                  />
                ) : (
                  <Play className="h-4 w-4" aria-hidden="true" />
                )}
                Start
              </button>
              <button
                type="button"
                disabled={!liveRunning || controlBusy !== null}
                onClick={() => void runControl('stop', stopLiveApp)}
                className="inline-flex items-center gap-2 rounded-xl bg-[#f1f3f4] px-4 py-2.5 text-[15px] font-medium text-navy transition-colors hover:bg-[#e7eaeb] disabled:cursor-not-allowed disabled:opacity-40"
              >
                {controlBusy === 'stop' ? (
                  <Loader2
                    className="h-4 w-4 animate-spin"
                    aria-hidden="true"
                  />
                ) : (
                  <Square className="h-4 w-4" aria-hidden="true" />
                )}
                Stop
              </button>
              <button
                type="button"
                disabled={controlBusy !== null}
                onClick={() =>
                  void runControl('voice', () =>
                    setVoice(!(live?.voice_on ?? false)),
                  )
                }
                aria-pressed={live?.voice_on ?? false}
                className="inline-flex items-center gap-2 rounded-xl bg-[#f1f3f4] px-4 py-2.5 text-[15px] font-medium text-navy transition-colors hover:bg-[#e7eaeb] disabled:cursor-not-allowed disabled:opacity-40"
              >
                {controlBusy === 'voice' ? (
                  <Loader2
                    className="h-4 w-4 animate-spin"
                    aria-hidden="true"
                  />
                ) : live?.voice_on ? (
                  <Volume2 className="h-4 w-4" aria-hidden="true" />
                ) : (
                  <VolumeX className="h-4 w-4" aria-hidden="true" />
                )}
                Voice {live?.voice_on ? 'on' : 'off'}
              </button>
            </div>

            {controlError && (
              <p className="mt-2 text-xs leading-relaxed text-[#b3261e]">
                {controlError}
              </p>
            )}
          </div>

          <div className="mt-4 shrink-0 border-t border-line" />

          <button
            type="button"
            onClick={handleSpeak}
            disabled={!sentence}
            className="mt-4 inline-flex h-[60px] shrink-0 items-center justify-center gap-3 rounded-xl bg-teal-dark text-[20px] font-medium text-white transition-colors hover:bg-teal disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Volume2 className="h-5 w-5" aria-hidden="true" />
            Speak
          </button>
        </section>
      </div>
    </div>
  )
}
