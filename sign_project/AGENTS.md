This is a sign-language mini project. Python 3.10/3.11, mediapipe==0.10.14
(legacy mp.solutions API, do not migrate to the Tasks API).
Do NOT change landmarks.py or FEATURE_DIM (273) once data is recorded:
training and live recognition must use the same features.
Camera frames are not mirrored before MediaPipe; only the preview is flipped.
Never delete anything in data/.