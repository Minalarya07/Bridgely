# Bridgely — frontend

React + Vite + TypeScript + Tailwind CSS v4 frontend for Bridgely.
Pages are being built one at a time from the supplied mockups.

## Run it

```bash
npm install
npm run dev
```

Dev server: http://localhost:5173

```bash
npm run build    # type-check + production build
npm run lint
```

## Routes

| Route | Page | Status |
| --- | --- | --- |
| `/` | Home — "How do you want to communicate?" | Built from mockup |
| `/sign` | Sign to text — live captions (no in-page camera) | Connected to `sign_project/api` |
| `/speech` | Speech to text (microphone) | Browser speech recognition |
| `/video` | Text to sign — text input + stitched sign video | Connected to `signtotext` |
| `/gaze` | Eye keyboard (gaze) | Interactive keyboard + dwell indicator |

Home cards navigate to the four mode pages; the sidebar does the same.

## Sign to text

- This page **never opens the webcam**. `live_app.py` owns the camera and opens
  its own window; the page is a read-only view of `GET /api/state`, polled
  every 500 ms.
- The base URL is `VITE_LIVE_API_URL` (default `http://localhost:8000`). Keep
  it absolute: the Vite proxy sends relative `/api/*` to the text-to-sign
  service on `:8001`.
- **Start** / **Stop** call `POST /api/start` and `POST /api/stop`; **Voice**
  calls `POST /api/voice`. When the snapshot is stale or the request fails, the
  page shows "Live app not running" instead of a frozen caption.
- **Speak** uses the browser's built-in speech synthesis for the current
  sentence.

### Text to sign

The Video page is connected to the FastAPI service in `../signtotext`:

```bash
cd ../signtotext
.venv/bin/python -m uvicorn app.main:app --reload --port 8001
```

The page sends `POST /api/plan` to resolve the text into word/letter clips,
then uses `GET /api/sign?text=...` as the `<video>` source for the stitched
mp4. Set `VITE_SIGN_API_URL` if the service is not on
`http://localhost:8001`.

From `frontend_pages`, both services can be started together with:

```bash
npm run dev:all
```

The frontend runs on `http://localhost:5173`; Vite proxies `/api/*` to the
Bridgely FastAPI service on port `8001`.

### Speech to text

The Speech page uses the browser's `SpeechRecognition` API (including
`webkitSpeechRecognition` for compatible browsers). Press the microphone
button to start/stop continuous interim transcription. Browsers that do not
support the API show the unsupported state; microphone permission is requested
by the shared status bar and again when listening starts if needed.

### Eye keyboard

The Gaze page provides the visual keyboard from the mockup. Keys, suggestions,
space and backspace are interactive. The highlighted key and progress bar
show the dwell-selection state.

#### Eye tracking

The page now includes a real webcam eye tracker powered by WebGazer.js
(lazy-loaded only when enabled):

- **Enable eye tracking** toggles the camera, face tracking and gaze
  prediction. The camera preview and face feedback box are shown in a panel.
- **Calibration**: a 3x3 grid of dots. Look at each dot and click it at
  least once; WebGazer records the gaze sample. Click **Finish calibration**
  when all dots are done.
- **Tracking**: a gaze cursor follows the predicted gaze. Looking at a key
  for about 1.1s fills the dwell bar and selects that key. A cooldown
  prevents accidental double selections.
- Recalibration is available at any time.

WebGazer runs entirely in the browser; no gaze data leaves the device.
The tracker is cleaned up on unmount and when tracking is disabled.

#### Word suggestions

Suggestions are dynamic and use the Gemini integration in the FastAPI backend:
prefix completion is used for an unfinished word, and contextual next-word
prediction is used after a completed word. Only the active word and its
immediate predecessor are sent; the full sentence is never sent. Results are
cached in memory and the local frequency vocabulary in
`src/lib/wordSuggestions.ts` is used automatically when Gemini is unavailable.

Set the Gemini key in the backend environment before starting both services:

```bash
export GEMINI_API_KEY="your-key-here"
npm run dev:all
```

The key is read by `signtotext/app/main.py` and is never included in frontend
JavaScript. Keep it out of Git and rotate it if it has been exposed.

Suggestions are dynamic and use the Gemini integration in the FastAPI backend:
prefix completion is used for an unfinished word, and contextual next-word
prediction is used after a completed word. Only the active word and its
immediate predecessor are sent; the full sentence is never sent. Results are
cached in memory and the local frequency vocabulary in
`src/lib/wordSuggestions.ts` is used automatically when Gemini is unavailable.

Set the Gemini key in the backend environment before starting both services:

```bash
export GEMINI_API_KEY="your-key-here"
npm run dev:all
```

The key is read by `signtotext/app/main.py` and is never included in frontend
JavaScript. Keep it out of Git and rotate it if it has been exposed.

### Captions from the backend

Caption state lives in `src/lib/useCaption.ts`. Send text from any integration:

```ts
import { setCaption, clearCaption } from './lib/useCaption'

setCaption('HELLO') // re-renders the caption panel
clearCaption()
```

Or dispatch a window event from non-React code (for example a WebSocket
handler):

```ts
window.dispatchEvent(
  new CustomEvent('bridgely:caption', { detail: { text: 'HELLO' } }),
)
```

With no caption, the panel shows the "Waiting for a sign…" placeholder and
Speak stays disabled.

## Structure

```
src/
  components/
    AppLayout.tsx  header (Bridgely wordmark), sidebar, status bar
    Icons.tsx      hand-drawn line icons (modes + sidebar)
    Logo.tsx       Bridgely app logo as SVG (mark + BRIDGELY wordmark)
  lib/
    useCaption.ts  caption event bridge for backend text
    useDevicePermissions.ts  camera/mic permission request + status
    signApi.ts     typed client for the text-to-sign FastAPI service
  pages/
    Home.tsx
    SignToText.tsx  live camera, view toggles, caption, Speak + Clear
    TextToSign.tsx  text input, clip plan, and stitched sign video
    SpeechToText.tsx browser speech recognition + live caption
    GazeKeyboard.tsx interactive keyboard + dwell state
    ModePlaceholder.tsx
  App.tsx          routes
  main.tsx         router entry
  index.css        Tailwind import + design tokens (@theme)
public/
  favicon.svg      same Bridgely logo artwork
```

## Design tokens

Defined in `src/index.css` under `@theme`, sampled from the mockups:

| Token | Value | Used for |
| --- | --- | --- |
| `navy` | `#0b1b3d` | wordmark, headings, labels |
| `teal` / `teal-dark` | `#2e9e93` / `#1f8a80` | icons, active states |
| `teal-light` | `#d7efeb` | active sidebar pill |
| `canvas` | `#faf9f7` | page background |
| `surface` | `#ffffff` | header, sidebar, cards |
| `line` | `#e8e6e1` | borders |
| `muted` | `#7b8087` | card subtitles |
| `ready` | `#2f9e6e` | status dot |

Typeface: **Poppins** (400/500/600/700), loaded in `index.html`.

## Layout measurements from the mockups

- Header: 96px tall, "Bridgely" wordmark at `38px` bold (no icon).
- Sidebar: 240px wide, 68px nav rows, 14px radius on the active pill.
- Main area: 48px top / 44px horizontal padding.
- Home mode cards: 316px tall, 16px radius, 24px gap, teal icon 104px,
  title 24px semibold, subtitle 22px muted.
- Sign to text: 1.55 : 1 split, camera panel `p-5`, 4:3 preview,
  caption card `p-7`, 88px caption text, 70px action buttons.
- Status bar: 62px tall, full width, `Camera ready · Mic ready`.

The status bar asks for camera + microphone access on load via
`useDevicePermissions` (see `src/lib/useDevicePermissions.ts`). It shows a green
dot with "Camera ready · Mic ready" only when both are granted; blocked devices
show a red dot and a Retry button, and the checking state is amber.

## Notes

- All navigation is real links with hover states and visible focus rings.
- `prefers-reduced-motion` disables transitions and animations.
- Native tooling (Vite, oxlint) is pinned to versions that run on Node 20.17.
