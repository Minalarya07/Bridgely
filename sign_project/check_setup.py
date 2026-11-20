"""Sprint 0: run this once after installing. Every line should say OK."""
import importlib
import shutil
import sys


def check_import(name, pip_name=None):
    try:
        mod = importlib.import_module(name)
        print(f"OK   {name} {getattr(mod, '__version__', '')}")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"FAIL {name}: {e}  ->  pip install {pip_name or name}")
        return False


print("Python", sys.version.split()[0])
if not (3, 9) <= sys.version_info[:2] <= (3, 12):
    print("WARN Python 3.10 or 3.11 is recommended for mediapipe 0.10.14")

all_ok = True
for mod, pip in [("numpy", None), ("cv2", "mediapipe"), ("mediapipe", "mediapipe==0.10.14"),
                 ("torch", None), ("sklearn", "scikit-learn"), ("gtts", "gTTS")]:
    all_ok &= check_import(mod, pip)

print("OK   ffmpeg found (needed later for Whisper)" if shutil.which("ffmpeg")
      else "WARN ffmpeg not found yet (install it before Sprint 4)")

# Webcam + MediaPipe test
try:
    import cv2
    from landmarks import LandmarkExtractor

    def open_camera():
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
        for idx in (0, 1, 2):
            for backend in backends:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    ok, frame = cap.read()
                    if ok:
                        return cap, frame, idx
                cap.release()
        return None, None, None

    cap, frame, cam_idx = open_camera()
    if cap is None:
        print("FAIL webcam: cannot open cameras 0-2 (close Zoom/Teams, check permissions)")
        all_ok = False
    else:
        cap.release()
        print(f"OK   webcam {cam_idx} frame {frame.shape[1]}x{frame.shape[0]}")
        ex = LandmarkExtractor()
        feat, _ = ex.features(ex.process(frame))
        print(f"OK   MediaPipe ran, feature vector length = {len(feat)} (expect 273)")
except Exception as e:  # noqa: BLE001
    print("FAIL webcam/MediaPipe test:", e)
    all_ok = False

print("\nAll good, you can start Sprint 1." if all_ok else "\nFix the FAIL lines above first.")
