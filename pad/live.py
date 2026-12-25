"""Desktop / Linux app: live webcam, a video file or pictures.

  python -m pad.live                 webcam 0 in a window (q quits)
  python -m pad.live --source 1      another camera
  python -m pad.live --source a.mp4  a video file; prints the verdict per second
  python -m pad.live --source a.jpg  one picture (no temporal evidence, so less reliable)
  add --headless to print instead of opening a window
"""
import argparse
import time

import cv2

from pad.decider import Decider, Decision
from pad.pipeline import CONFIG, FaceDetector, SpoofScorer, largest

TEXT = {"REAL": "REAL FACE", "NON_REAL": "NON-REAL FACE", "CHECKING": "Checking...", "TOO_FAR": "Come closer", "NO_FACE": "No face"}
COLOR = {"REAL": (61, 128, 21), "NON_REAL": (28, 28, 185)}


class Liveness:
    """Feed frames (BGR) with increasing timestamps in seconds."""

    def __init__(self, threads=4):
        self.detect, self.score = FaceDetector(threads=threads), SpoofScorer(threads=threads)
        self.decider = Decider(CONFIG["threshold"], CONFIG["min_frames"], CONFIG["window"], hysteresis=CONFIG["hysteresis"], min_face_fraction=CONFIG["min_face_fraction"])

    def __call__(self, img, now):
        face = largest(self.detect(img))
        d = self.decider.track(face, min(img.shape[:2]), now)
        if d is None: d = self.decider.add(self.score(img, face))
        return d, face


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0"); ap.add_argument("--headless", action="store_true"); a = ap.parse_args()
    app = Liveness()
    if a.source.lower().endswith((".jpg", ".jpeg", ".png")):
        img = cv2.imread(a.source)
        if img is None: raise SystemExit(f"cannot read {a.source}")
        d = Decision("NO_FACE")
        for i in range(CONFIG["min_frames"]): d, _ = app(img, i * 0.03)
        print(f"{TEXT[d.verdict]}  confidence {d.confidence:.0%}"); return
    camera = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if camera else a.source)
    if not cap.isOpened(): raise SystemExit(f"cannot open {a.source}")
    if camera: cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    rate, n, shown, fps, prev = cap.get(cv2.CAP_PROP_FPS) or 30, 0, -1.0, 0.0, time.perf_counter()
    while True:
        ok, img = cap.read()
        if not ok: break
        t = time.perf_counter(); now = t if camera else n / rate; n += 1
        d, face = app(img, now)
        end = time.perf_counter(); ms = (end - t) * 1e3; fps = 0.9 * fps + 0.1 / max(end - prev, 1e-6); prev = end
        if a.headless or not camera:
            if now - shown >= 1: shown = now; print(f"{now if not camera else 0:6.1f}s  {TEXT[d.verdict]:14} confidence {d.confidence:4.0%}  {ms:5.1f} ms")
            if a.headless: continue
        c = COLOR.get(d.verdict, (105, 85, 71))
        if face: cv2.rectangle(img, (int(face.x), int(face.y)), (int(face.x + face.w), int(face.y + face.h)), c, 3)
        cv2.rectangle(img, (0, 0), (img.shape[1], 70), c, -1)
        cv2.putText(img, f"{TEXT[d.verdict]}  {d.confidence:.0%}   {ms:.0f} ms  {fps:.0f} FPS", (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow("Face liveness", img)
        if cv2.waitKey(1) & 0xFF == ord("q"): break
    cap.release()


if __name__ == "__main__":
    main()
