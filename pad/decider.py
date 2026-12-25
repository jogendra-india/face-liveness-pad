"""Per-frame spoof logits to a verdict. Same rules as android/core Decider.kt: REAL must be earned, anything unclear is NON-REAL."""
import math
from collections import deque
from dataclasses import dataclass


@dataclass
class Decision:
    verdict: str  # NO_FACE, TOO_FAR, CHECKING, REAL, NON_REAL
    confidence: float = 0.0


class Decider:
    def __init__(self, threshold, min_frames=3, window=8, max_gap=0.4, hysteresis=0.5, min_face_fraction=0.3):
        self.threshold, self.min_frames, self.max_gap = threshold, min_frames, max_gap
        self.hysteresis, self.min_face_fraction = hysteresis, min_face_fraction
        self.logits, self.face, self.time, self.last = deque(maxlen=window), None, 0.0, "NO_FACE"

    def track(self, face, short_side, now):
        """Call before scoring; short_side is the shorter side of the frame in pixels. Returns a Decision when the frame needs no score, else None."""
        if self.face is not None and (now - self.time > self.max_gap or (face is not None and iou(self.face, face) < 0.3)):
            self.logits.clear()
            self.face, self.last = None, "NO_FACE"
        if face is None:
            return Decision("NO_FACE") if self.face is None else self.current()
        self.face, self.time = face, now
        if face.w / short_side < self.min_face_fraction:
            self.logits.clear()
            self.last = "TOO_FAR"
            return Decision("TOO_FAR")
        return None

    def add(self, logit):
        self.logits.append(logit if math.isfinite(logit) else 30.0)  # a broken score counts as an attack
        return self.current()

    def current(self):
        if len(self.logits) < self.min_frames:
            return Decision("CHECKING")
        mean = sum(self.logits) / len(self.logits)
        limit = self.threshold - self.hysteresis if self.last == "NON_REAL" else self.threshold
        self.last = "REAL" if mean < limit else "NON_REAL"
        p = 1 / (1 + math.exp(-max(-30.0, min(30.0, mean - self.threshold))))
        return Decision(self.last, max(p, 1 - p))


def iou(a, b):
    w = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    h = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    return w * h / (a.w * a.h + b.w * b.h - w * h)
