import { Play, X, Loader2, AlertCircle, RotateCcw } from 'lucide-react'
import { useState } from 'react'
import { createSignPlan, signVideoUrl, type SignPlan } from '../lib/signApi'

const cardShadow =
  'shadow-[0_2px_8px_rgba(16,24,40,0.05),0_12px_28px_rgba(16,24,40,0.05)]'

export function TextToSign() {
  const [text, setText] = useState('hello thank you')
  const [plan, setPlan] = useState<SignPlan | null>(null)
  const [videoUrl, setVideoUrl] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  async function playSigns(event?: React.FormEvent) {
    event?.preventDefault()
    const value = text.trim()
    if (!value || loading) return

    setLoading(true)
    setError('')
    try {
      const nextPlan = await createSignPlan(value)
      setPlan(nextPlan)
      setVideoUrl(signVideoUrl(value))
    } catch (cause) {
      setPlan(null)
      setVideoUrl('')
      setError(cause instanceof Error ? cause.message : 'Could not create sign video.')
    } finally {
      setLoading(false)
    }
  }

  function clear() {
    setText('')
    setPlan(null)
    setVideoUrl('')
    setError('')
  }

  return (
    <div className="flex h-full min-h-0 flex-col px-4 pb-6 pt-6 sm:px-6 lg:overflow-hidden lg:px-11 lg:pb-6 lg:pt-6">
      <h1 className="shrink-0 text-[34px] font-semibold leading-tight tracking-tight text-navy">
        Text to sign
      </h1>

      <form
        onSubmit={playSigns}
        className={`mt-5 shrink-0 rounded-3xl border border-line bg-surface p-5 ${cardShadow}`}
      >
        <div className="flex h-[54px] items-center rounded-xl border border-[#cfd3d2] bg-white px-4">
          <input
            value={text}
            onChange={(event) => setText(event.target.value)}
            maxLength={500}
            aria-label="Text to translate into sign language"
            placeholder="Type something to sign…"
            className="min-w-0 flex-1 bg-transparent text-[22px] text-navy outline-none placeholder:text-muted"
          />
          <button
            type="button"
            onClick={clear}
            aria-label="Clear text"
            className="rounded-full p-1.5 text-muted transition-colors hover:bg-canvas hover:text-navy"
          >
            <X className="h-6 w-6" />
          </button>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <div className="flex min-w-0 flex-1 flex-wrap gap-3">
            {plan?.segments.length ? (
              plan.segments.map((segment, index) => (
                <span
                  key={`${segment.text}-${index}`}
                  className="inline-flex items-center gap-2 rounded-xl bg-teal-light px-4 py-2 text-[17px] font-medium uppercase text-teal-dark"
                >
                  {segment.text}
                  <button
                    type="button"
                    onClick={clear}
                    aria-label={`Remove ${segment.text}`}
                    className="text-teal-dark/70 hover:text-teal-dark"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </span>
              ))
            ) : (
              <span className="text-sm text-muted">
                Enter text to see the sign clips here.
              </span>
            )}
          </div>

          <button
            type="submit"
            disabled={!text.trim() || loading}
            className="inline-flex h-[58px] shrink-0 items-center justify-center gap-3 rounded-xl bg-teal-dark px-7 text-[20px] font-medium text-white transition-colors hover:bg-teal disabled:cursor-not-allowed disabled:opacity-45"
          >
            {loading ? (
              <Loader2 className="h-6 w-6 animate-spin" aria-hidden="true" />
            ) : (
              <Play className="h-6 w-6 fill-current" aria-hidden="true" />
            )}
            {loading ? 'Preparing…' : 'Play signs'}
          </button>
        </div>
      </form>

      {error && (
        <div
          role="alert"
          className="mt-3 flex shrink-0 items-center gap-2 rounded-xl border border-red-200 bg-red-50 px-4 py-2.5 text-sm text-red-700"
        >
          <AlertCircle className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{error}</span>
          <button
            type="button"
            onClick={() => void playSigns()}
            className="ml-auto inline-flex items-center gap-1 font-semibold hover:underline"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Retry
          </button>
        </div>
      )}

      <section
        className={`mt-5 flex min-h-0 flex-1 flex-col overflow-hidden rounded-3xl border border-line bg-surface ${cardShadow}`}
        aria-label="Sign video"
      >
        <div className="relative min-h-0 flex-1 bg-[#f6f7f5]">
          {videoUrl ? (
            <video
              key={videoUrl}
              src={videoUrl}
              controls
              autoPlay
              playsInline
              className="h-full w-full object-contain"
            >
              Your browser does not support embedded video.
            </video>
          ) : (
            <div className="flex h-full flex-col items-center justify-center gap-4 text-center">
              <span className="inline-flex h-16 w-16 items-center justify-center rounded-full bg-navy text-white">
                <Play className="ml-1 h-8 w-8 fill-current" aria-hidden="true" />
              </span>
              <p className="text-lg font-medium text-navy">
                Your sign video will appear here
              </p>
              <p className="max-w-sm text-sm text-muted">
                Type a sentence above and choose Play signs to create a video
                from the Bridgely sign library.
              </p>
            </div>
          )}
        </div>

        <div className="shrink-0 border-t border-line px-5 py-4">
          <div className="h-2 overflow-hidden rounded-full bg-[#d9dcdb]">
            <div className={`h-full rounded-full bg-teal-dark ${videoUrl ? 'w-1/4' : 'w-0'}`} />
          </div>
          <p className="mt-2 text-[17px] text-muted">
            {plan?.segments.length
              ? `${plan.segments.length} clip${plan.segments.length === 1 ? '' : 's'}`
              : 'No clips yet'}
          </p>
        </div>
      </section>
    </div>
  )
}
