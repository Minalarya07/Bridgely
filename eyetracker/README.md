# Eye-gaze typing

A webcam keyboard for a mini project. MediaPipe Face Landmarker tracks both irises. Calibration on the nine keys maps that to the grid, and looking at a key for about a second selects it. Webcam gaze is only accurate to a few degrees, so the keys stay large.

This is a demo, not a medical device. It works best if you keep your head still.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The first launch downloads the Face Landmarker model (about 4 MB) into `models/`.

On macOS, allow Camera access for the app that runs the script (Terminal or Cursor).

Check the model without opening a window:

```bash
python main.py --self-check
```

## How to use it

1. Put your face inside the box on the camera view and hold still. That locks your head pose. Samples are kept only while your head stays in the box.
2. Look at each orange dot with your eyes, not by turning your head. After each round the app trains a small regression from those looks, then checks four new dots. If the check misses, it adds more dots and trains again, up to three rounds.
3. Look at a letter group (`ABC`, `DEF`, …) and hold for about 0.9 seconds. The bar along the bottom of the key fills, then the group opens into large letter keys.
4. Suggestions sit above the grid. With an empty word they are phrases (`Yes`, `No`, `Help`, `Water`, `Thanks`, `Please`). After a few letters they are dictionary completions.
5. **Speak** reads the text aloud with the macOS `say` command (or pyttsx3 on other systems). **Back** leaves a letter group. **Delete**, **Undo**, and **Space** are always on the bottom row.

Mouse click also selects a key, so you can try the keyboard without the camera being perfect. `Q` quits, `C` recalibrates, and `+` / `-` change the dwell time. When you quit, the terminal prints selections, characters, and a rough words-per-minute output rate.

## Layout

```
eye_type/tracker.py       webcam frames → iris ratios, blink, head proxy
eye_type/filters.py       median + One Euro smoothing, blink hold
eye_type/calibration.py   staged looks, then a small ridge regression
eye_type/head_box.py      head box used to accept or reject frames
eye_type/dwell.py         dwell timer and cooldown
eye_type/layout.py        3×3 groups and the letter screen
eye_type/text_engine.py   text, undo, phrases, word completion
eye_type/app.py           camera loop and on-screen keyboard
```

## Limits

- Keep your head still. Turning it moves the iris even when you look at the same place. The sidebar warns you, and a large movement pauses selection.
- Do not expect a full QWERTY. Targets are large on purpose.
- Glasses, backlight, and a dark room will hurt tracking. The camera view should show a stable iris dot before you trust the keyboard.
- Accuracy numbers from one person in one room are not a user study. The report's evaluation plan (several people, lighting, glasses) is the next step.

## Tests

```bash
python -m unittest tests/test_core.py
```
