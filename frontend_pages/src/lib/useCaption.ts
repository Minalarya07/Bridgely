import { useEffect, useState } from 'react'

/**
 * Caption bridge for the Sign to text page.
 *
 * The recognition backend (or any other code) publishes text with
 * `setCaption("HELLO")`; the page re-renders automatically. It also listens
 * for a `bridgely:caption` window event, so a non-React integration such as a
 * WebSocket handler can do:
 *
 *   window.dispatchEvent(
 *     new CustomEvent('bridgely:caption', { detail: { text: 'HELLO' } }),
 *   )
 */
const CAPTION_EVENT = 'bridgely:caption'

type CaptionDetail = { text: string }

export function setCaption(text: string) {
  window.dispatchEvent(
    new CustomEvent<CaptionDetail>(CAPTION_EVENT, { detail: { text } }),
  )
}

export function clearCaption() {
  setCaption('')
}

export function useCaption() {
  const [caption, setCaptionState] = useState('')

  useEffect(() => {
    function handleCaption(event: Event) {
      const { text } = (event as CustomEvent<CaptionDetail>).detail
      setCaptionState(typeof text === 'string' ? text : '')
    }

    window.addEventListener(CAPTION_EVENT, handleCaption)
    return () => window.removeEventListener(CAPTION_EVENT, handleCaption)
  }, [])

  return { caption, setCaption, clearCaption }
}
