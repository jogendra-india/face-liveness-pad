"""Reference face-PAD pipeline. The Android app (Kotlin) implements exactly the same maths.

All images are uint8 BGR arrays (H, W, 3). Every score is oriented so that HIGHER = MORE LIKELY A SPOOF.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent.parent / "models"


def session(name: str, threads: int = 2) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.log_severity_level = 3
    return ort.InferenceSession(str(MODELS / name), opts, providers=["CPUExecutionProvider"])


@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float
    landmarks: np.ndarray = field(repr=False)  # (5, 2): right eye, left eye, nose, mouth corners

    @property
    def center(self):
        return self.x + self.w / 2, self.y + self.h / 2


def letterbox(img: np.ndarray, size: int, fill: int = 0) -> tuple[np.ndarray, float]:
    """Fit into a size x size square, anchored top-left. Returns the square and the scale used."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    out = np.full((size, size, 3), fill, np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, scale


def chw(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32).transpose(2, 0, 1)[None]


class FaceDetector:
    """YuNet at 320 x 320."""

    SIZE = 320

    def __init__(self, threshold: float = 0.7, threads: int = 2):
        self.net, self.threshold = session("yunet_320.onnx", threads), threshold

    def __call__(self, img: np.ndarray) -> list[Face]:
        square, scale = letterbox(img, self.SIZE)
        out = self.net.run(None, {self.net.get_inputs()[0].name: chw(square)})
        boxes, scores, points = [], [], []
        for i, stride in enumerate((8, 16, 32)):
            cls, obj, box, kps = (out[i + 3 * k][0] for k in range(4))
            score = np.sqrt(np.clip(cls[:, 0], 0, 1) * np.clip(obj[:, 0], 0, 1))
            for j in np.flatnonzero(score >= self.threshold):
                row, col = divmod(int(j), self.SIZE // stride)
                cx, cy = (col + box[j, 0]) * stride, (row + box[j, 1]) * stride
                w, h = np.exp(box[j, 2]) * stride, np.exp(box[j, 3]) * stride
                boxes.append([cx - w / 2, cy - h / 2, w, h])
                scores.append(float(score[j]))
                points.append((kps[j].reshape(5, 2) + (col, row)) * stride)
        if not boxes:
            return []
        keep = nms(np.array(boxes), np.array(scores), 0.3)
        return [Face(*(float(v) / scale for v in boxes[k]), scores[k], np.array(points[k]) / scale) for k in keep]


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    order, keep = list(np.argsort(-scores)), []
    x1, y1, w, h = boxes.T
    x2, y2 = x1 + w, y1 + h
    while order:
        i = order.pop(0)
        keep.append(int(i))
        rest = []
        for j in order:
            iw = min(x2[i], x2[j]) - max(x1[i], x1[j])
            ih = min(y2[i], y2[j]) - max(y1[i], y1[j])
            inter = max(0.0, iw) * max(0.0, ih)
            if inter / (w[i] * h[i] + w[j] * h[j] - inter) <= thr:
                rest.append(j)
        order = rest
    return keep


def largest(faces: list[Face]) -> Face | None:
    return max(faces, key=lambda f: f.w * f.h, default=None)


def minivision_crop(img: np.ndarray, face: Face, scale: float, size: int = 80) -> np.ndarray:
    """Upstream Minivision crop: box x scale, shifted (not padded) back inside the image."""
    ih, iw = img.shape[:2]
    scale = min((ih - 1) / face.h, (iw - 1) / face.w, scale)
    nw, nh = face.w * scale, face.h * scale
    cx, cy = face.center
    x1, y1, x2, y2 = cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2
    if x1 < 0:
        x2, x1 = x2 - x1, 0
    if y1 < 0:
        y2, y1 = y2 - y1, 0
    if x2 > iw - 1:
        x1, x2 = x1 - (x2 - iw + 1), iw - 1
    if y2 > ih - 1:
        y1, y2 = y1 - (y2 - ih + 1), ih - 1
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    return cv2.resize(img[y1:int(y2) + 1, x1:int(x2) + 1], (size, size), interpolation=cv2.INTER_LINEAR)


def square_crop(img: np.ndarray, face: Face, scale: float) -> np.ndarray:
    """Square of scale x the longer face side; missing borders are mirrored."""
    ih, iw = img.shape[:2]
    side = int(max(face.w, face.h) * scale)
    cx, cy = face.center
    x, y = int(cx - side / 2), int(cy - side / 2)
    pad = max(0, -x, -y, x + side - iw, y + side - ih)
    x1, y1, x2, y2 = max(0, x), max(0, y), min(iw, x + side), min(ih, y + side)
    part = img[y1:y2, x1:x2]
    if pad == 0:
        return part
    return cv2.copyMakeBorder(part, y1 - y, y + side - y2, x1 - x, x + side - x2, cv2.BORDER_REFLECT_101)


CONFIG = json.loads((MODELS / "config.json").read_text())


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


class SpoofScorer:
    """CLIP head on the face plus a quarter of the two MiniFASNets that also see its surroundings. Returns logits."""

    def __init__(self, threads: int = 2, clip: str | None = None):
        self.v2, self.v1se = session("minifas_v2.onnx", threads), session("minifas_v1se.onnx", threads)
        self.clip = session(clip or CONFIG["clip_model"], threads)

    def parts(self, img: np.ndarray, face: Face) -> dict[str, float]:
        a = self.v2.run(None, {"input": chw(minivision_crop(img, face, 2.7))})[0][0]
        b = self.v1se.run(None, {"input": chw(minivision_crop(img, face, 4.0))})[0][0]
        return {"minifas_v2": 1 - float(a[1]), "minifas_v1se": 1 - float(b[1]), "clip": self.clip_logit(img, face)}

    def clip_logit(self, img: np.ndarray, face: Face, net=None) -> float:
        crop = square_crop(img, face, CONFIG["clip_crop"])
        method = cv2.INTER_AREA if crop.shape[0] > 224 else cv2.INTER_LINEAR
        x = chw(cv2.resize(crop, (224, 224), interpolation=method)[:, :, ::-1]) / 255
        return float((net or self.clip).run(None, {"input": x})[0][0])

    def __call__(self, img: np.ndarray, face: Face) -> float:
        return fuse(self.parts(img, face))


def fuse(p: dict[str, float]) -> float:
    return p["clip"] + CONFIG["minifas_weight"] * (logit(p["minifas_v2"]) + logit(p["minifas_v1se"])) / 2
