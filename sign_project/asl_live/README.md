# asl_live — offline ASL word recognition and webcam capture

Loads the pre-trained 250-word `Transformer_Model_ASL` and runs it on landmark
sequences. **No training happens here.**

## Files

| File | Purpose |
| --- | --- |
| `config.py` | Paths to the read-only reference files, plus camera/FPS settings for the later webcam stage. |
| `labels.py` | Reads `sign_to_prediction_index_map.json` out of `samples.zip` and gives index <-> word lookups. |
| `model_def.py` | The notebook architecture: `Preprocess`, `SmartMasking`, `ECA`, `LateDropout`, `CausalDWConv1D`, attention, `Conv1DBlock`, `TransformerBlock`, `SignLanguageTransformer`. |
| `predict.py` | Public API: `predict_sequence(raw)` -> 250 probabilities, `top_k(probs, k)`. |
| `test_golden.py` | Runs the 60 sample parquet files and prints top-1 / top-5 accuracy. |

## Sprint B: webcam capture and measurement

These files do **not** train anything. They capture raw webcam landmarks,
measure the three unknown conventions, and save the winning settings.

| File | Purpose |
| --- | --- |
| `dataset_stats.py` | Measures training sequence length, face width/height ratio and hand presence from the golden samples. Writes `dataset_stats.json`. |
| `capture.py` | `WebcamLandmarks.process(frame_bgr)` -> `[543, 3]`; `apply_live_transforms()` applies `MIRROR_X`, `SWAP_HANDS`, `X_SCALE`, `FRAME_STRIDE`, `RESAMPLE` from `config.py`; `python -m asl_live.capture` profiles the live loop. |
| `diagnose_live.py` | Asks for a word, measures your webcam face ratio/fps, records raw clips + timestamps on SPACE, then scores the 48 setting combinations on the clip. |
| `settings_summary.py` | Re-scores every saved clip, ranks all combinations, prints per-word mean rank/top-1, writes `live_settings.json` (loaded by `config.py`). |

Commands (from the project root):

```powershell
.\.venv311\Scripts\python.exe -m asl_live.dataset_stats
.\.venv311\Scripts\python.exe -m asl_live.capture
.\.venv311\Scripts\python.exe -m asl_live.diagnose_live
.\.venv311\Scripts\python.exe -m asl_live.settings_summary
```

Raw clips go to `asl_live/clips/<word>_<n>.npy`, with the capture time of every
frame in the matching `<word>_<n>_t.npy` (seconds since the first frame).
Old clips without a timestamp sidecar still load and score; only resampling is
skipped for them. The diagnosis grid covers mirroring, hand swapping, frame
stride, resampling on/off and two x-scales; `settings_summary.py` picks the
winner by mean rank of the intended word and top-1 accuracy, and prints the same
numbers per word. Restart the script after `settings_summary.py` writes
`live_settings.json`.

## Sprint C: frame-rate profiling and resampling

The live loop was limited by MediaPipe Holistic, not by the camera or the
transforms. `python -m asl_live.capture` prints per-frame timings for camera
read, Holistic, `apply_live_transforms` and the preview, plus the measured fps.
Sprint C uses 640x480 frames and `model_complexity=0`; both are set in
`config.py` (`CAMERA_WIDTH`, `CAMERA_HEIGHT`, `HOLISTIC_MODEL_COMPLEXITY`).

`apply_live_transforms(..., timestamps=..., resample=True)` linearly
interpolates a clip onto a uniform `RESAMPLE_FPS` (~30 fps) timeline before the
stride and per-frame transforms. A coordinate that is NaN in the frames used
for a blend stays NaN, so a missing hand is never invented.

## Sprint D: live sign-to-text subtitles

`live_app.py` turns the webcam into a subtitle feed. It runs Holistic on every
frame, starts a sign when a hand is visible and moving, and ends it after the
hands are absent or still for `SIGN_STILL_SECONDS`. Finished segments go through
the same `apply_live_transforms()` + `predict_sequence()` path as
`settings_summary.py`, using the saved `live_settings.json` values.

A word is shown only if it is in `DEMO_VOCAB` and its probability reaches
`CONFIDENCE_THRESHOLD`. The screen shows the raw words on a small line, the
status (`waiting` / `signing` / `processing`) and the live fps; Sprint E adds
the smoothed sentence as the main subtitle. `Q` quits, `C` clears the
history, `D` toggles a top-3 debug overlay. The same word is not appended twice
within `DUPLICATE_WINDOW_SECONDS`.

```powershell
.\.venv311\Scripts\python.exe -m asl_live.live_app
```

All Sprint D thresholds live in `config.py`. If detection misbehaves, tune
`SIGN_MOVEMENT_THRESHOLD` first, then `SIGN_STILL_SECONDS`; use
`CONFIDENCE_THRESHOLD` to trade missed words against false ones.

## Sprint E: rule-based grammar smoothing

`smoothing.py` turns the accepted words into one readable sentence. It is pure
rule-based code (no LLM, no network, no camera): drop consecutive duplicates,
replace known word tuples with `PHRASES`, then join, capitalise and end with
`.`, `?` or `!`. `live_app.py` finalises the current sentence after
`SENTENCE_PAUSE_SECONDS` (2.5 s) without a new word, shows the raw words on the
small line and the smoothed sentence as the main subtitle. `C` clears both.

```powershell
.\.venv311\Scripts\python.exe -m asl_live.test_smoothing
```

The five starter phrases in `config.py` cover `DEMO_VOCAB`, including the
multi-word `("yes", "water") -> "Yes, water please"`. To add more, add a
lowercase tuple to `PHRASES`; the longest tuple wins. For example:
`("water", "help"): "I need water"` (also add `"help"` to `DEMO_VOCAB` so the
word is accepted by the live app).

## Input contract

`predict_sequence` takes one raw sequence:

```
float32 numpy array, shape [T, 543, 3]
landmark order: face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542
missing landmark = NaN
```

Everything else (frame filtering, normalisation, padding, label lookup) is
handled inside the package.

## Run the golden test

From the project root, using the Python 3.11 environment:

```powershell
.\.venv311\Scripts\python.exe -m asl_live.test_golden
.\.venv311\Scripts\python.exe -m asl_live.test_golden --limit 5
```

Expected result on the provided samples: top-1 ~0.95, top-5 1.00. These files
come from the training set, so this checks the plumbing, not webcam accuracy.

## Pipeline, step by step (viva notes)

1. **Read parquet** -> `[T, 543, 3]`, rows placed by `frame` and
   `type` offset + `landmark_index`.
2. **Drop frames** where every selected landmark is NaN.
3. **`Preprocess`**
   - centre on face landmark 17, fall back to 0.5 if missing,
   - keep the 118 selected nodes (lips, both hands, nose, both eyes),
   - divide by the NaN-std over time and nodes,
   - truncate to 384 frames, keep only x and y,
   - append velocity and acceleration (zero-padded at the end),
   - replace remaining NaNs with 0.
4. **Pad** the sequence to 384 frames with `PAD = -100`.
5. **Model**: `Dense` stem -> 3x `Conv1DBlock` -> `TransformerBlock` -> 3x
   `Conv1DBlock` -> `TransformerBlock` -> `Dense(384)` -> global average pool
   -> `Dense(250)`.
6. **Softmax** -> top-5 words.

`SmartMasking` uses `-100` rows to build a mask so padding does not affect the
attention or the average pooling.

## Why the label order is safe

The notebook built labels with `sorted(train_df["sign"].unique())`. The provided
`sign_to_prediction_index_map.json` already stores its keys in that same sorted
order (`TV` = 0 ... `zipper` = 249), so both orders agree.
