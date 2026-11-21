This is a sign-language mini project. Python 3.10/3.11, mediapipe==0.10.14
(legacy mp.solutions API, do not migrate to the Tasks API).
Do NOT change landmarks.py or FEATURE_DIM (273) once data is recorded:
training and live recognition must use the same features.
Camera frames are not mirrored before MediaPipe; only the preview is flipped.
Never delete anything in data/.
## CURRENT DIRECTION (supersedes the earlier 10-sign plan)
Goal: live ASL sign-to-text (isolated words) from a laptop webcam, using a model already
trained on the Google "asl-signs" Kaggle dataset (250 words, MediaPipe landmarks).
Out of scope for now: text/speech-to-sign, Whisper, eye-tracking keyboard. A friend builds
text-to-sign and we integrate later.
We do NOT collect training data and do NOT retrain unless I explicitly ask.
New work lives in asl_live/. The old 10-sign scripts are legacy: leave them alone.
Environment: Windows. Use the venv named venv311 (Python 3.11). Ignore .venv, it is an old
Python 3.13 environment. mediapipe==0.10.14 (legacy mp.solutions.holistic). Ask before
changing pinned versions.
Model input contract: per frame a 543x3 array of MediaPipe Holistic landmarks in this order:
face 0-467, left_hand 468-488, pose 489-521, right_hand 522-542. Undetected = NaN.
Training frames came from phone selfie cameras: keep aspect-ratio and frame-rate handling
configurable in asl_live/config.py, do not hard-code.
asl_live/reference/ is read-only. Never edit or delete it.
Never run git commit or git push. Never delete files.
Keep code simple and commented: I must be able to explain every part in a viva.