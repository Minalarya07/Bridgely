import { Mic, MicOff, ShieldCheck } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

type SpeechRecognitionEventLike = {
  results: ArrayLike<ArrayLike<{ transcript: string }>>
}

type SpeechRecognitionLike = {
  continuous: boolean
  interimResults: boolean
  lang: string
  onresult: ((event: SpeechRecognitionEventLike) => void) | null
  onend: (() => void) | null
  onerror: (() => void) | null
  start: () => void
  stop: () => void
}

type SpeechWindow = Window & {
  SpeechRecognition?: new () => SpeechRecognitionLike
  webkitSpeechRecognition?: new () => SpeechRecognitionLike
}

const waveform = [4, 8, 13, 20, 30, 17, 8, 23, 36, 24, 12, 7, 22, 34, 17, 9, 25, 37, 21, 12, 6, 18, 30, 17, 8, 5]

export function SpeechToText() {
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null)
  const [listening, setListening] = useState(false)
  const [caption, setCaption] = useState('')
  const [supported, setSupported] = useState(true)
  const [permissionError, setPermissionError] = useState(false)

  useEffect(() => {
    const SpeechRecognition =
      (window as SpeechWindow).SpeechRecognition ??
      (window as SpeechWindow).webkitSpeechRecognition

    if (!SpeechRecognition) {
      setSupported(false)
      return
    }

    const recognition = new SpeechRecognition()
    recognition.continuous = true
    recognition.interimResults = true
    recognition.lang = 'en-US'
    recognition.onresult = (event) => {
      const words: string[] = []
      for (let index = 0; index < event.results.length; index += 1) {
        words.push(event.results[index][0].transcript)
      }
      setCaption(words.join(' ').trim())
    }
    recognition.onend = () => setListening(false)
    recognition.onerror = () => {
      setListening(false)
      setPermissionError(true)
    }
    recognitionRef.current = recognition

    return () => recognition.stop()
  }, [])

  function toggleListening() {
    const recognition = recognitionRef.current
    if (!recognition) return
    setPermissionError(false)
    if (listening) {
      recognition.stop()
    } else {
      recognition.start()
      setListening(true)
    }
  }

  return (
    <div className="flex h-full min-h-0 flex-col px-4 pb-6 pt-6 sm:px-6 lg:overflow-hidden lg:px-11 lg:pb-6 lg:pt-6">
      <h1 className="shrink-0 text-[34px] font-semibold leading-tight tracking-tight text-navy">
        Speech to text
      </h1>

      <div className="flex min-h-0 flex-1 flex-col items-center justify-center">
        <button
          type="button"
          onClick={toggleListening}
          disabled={!supported}
          aria-label={listening ? 'Stop listening' : 'Start listening'}
          className={`flex h-36 w-36 items-center justify-center rounded-full text-white shadow-lg transition-colors ${
            listening ? 'bg-teal-dark hover:bg-teal' : 'bg-teal hover:bg-teal-dark'
          } disabled:cursor-not-allowed disabled:opacity-40`}
        >
          {listening ? (
            <Mic className="h-16 w-16" aria-hidden="true" />
          ) : (
            <MicOff className="h-14 w-14" aria-hidden="true" />
          )}
        </button>

        <p className="mt-4 text-[26px] font-semibold text-teal-dark">
          {supported ? (listening ? 'Listening' : 'Tap to listen') : 'Not supported'}
        </p>

        <div className="mt-5 flex h-12 items-center gap-1.5 text-teal-dark" aria-hidden="true">
          {waveform.map((height, index) => (
            <span
              key={index}
              className={`w-1.5 rounded-full ${listening ? 'animate-pulse' : ''}`}
              style={{ height: `${listening ? height : 4}px`, animationDelay: `${index * 35}ms` }}
            />
          ))}
        </div>

        <div className="mt-5 inline-flex items-center gap-2 rounded-full border border-line bg-surface px-5 py-2.5 text-[16px] text-navy shadow-sm">
          <ShieldCheck className="h-5 w-5 text-teal-dark" aria-hidden="true" />
          Noise filter on
        </div>

        <section
          className="mt-7 w-full max-w-3xl rounded-3xl border border-line bg-surface px-7 py-5 shadow-[0_2px_8px_rgba(16,24,40,0.05),0_12px_28px_rgba(16,24,40,0.05)]"
          aria-label="Live caption"
        >
          <p className="text-[17px] text-muted">Live caption</p>
          <p className="mt-4 min-h-[74px] break-words text-[42px] font-semibold leading-tight tracking-tight text-navy">
            {caption || <span className="text-muted">Start speaking…</span>}
          </p>
        </section>

        {permissionError && (
          <p role="alert" className="mt-3 text-sm text-red-600">
            Microphone access was blocked. Allow microphone access and try again.
          </p>
        )}
      </div>
    </div>
  )
}
