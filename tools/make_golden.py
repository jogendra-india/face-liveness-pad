"""Write the drawn test pictures and the Python answers the Kotlin code must reproduce."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pad.pipeline import FaceDetector, SpoofScorer, fuse, largest

out = Path(__file__).resolve().parent.parent / "tests" / "golden"; out.mkdir(parents=True, exist_ok=True)

def cartoon(w, h, cx, cy, r, phone=False, seed=0):
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(60, 200, (h, w, 3), np.uint8), (0, 0), 9)
    if phone:
        cv2.rectangle(img, (int(cx - r * 1.6), int(cy - r * 2.6)), (int(cx + r * 1.6), int(cy + r * 2.6)), (15, 15, 15), -1)
        cv2.rectangle(img, (int(cx - r * 1.5), int(cy - r * 2.3)), (int(cx + r * 1.5), int(cy + r * 2.3)), (210, 200, 190), -1)
    P = lambda dx, dy: (int(cx + dx * r), int(cy + dy * r))
    cv2.ellipse(img, P(0, -.35), (int(r * .92), int(r * 1.05)), 0, 0, 360, (30, 35, 45), -1)
    cv2.rectangle(img, P(-.35, .9), P(.35, 1.7), (120, 150, 200), -1)
    cv2.ellipse(img, P(0, 0), (int(r * .78), int(r * 1.1)), 0, 0, 360, (140, 172, 222), -1)
    for s in (-1, 1):
        cv2.ellipse(img, P(.32 * s, -.38), (int(r * .2), int(r * .05)), 0, 0, 360, (40, 45, 60), -1)
        cv2.ellipse(img, P(.32 * s, -.18), (int(r * .16), int(r * .08)), 0, 0, 360, (240, 240, 240), -1)
        cv2.circle(img, P(.32 * s, -.18), int(r * .07), (30, 40, 60), -1)
    cv2.ellipse(img, P(0, .18), (int(r * .13), int(r * .08)), 0, 0, 180, (95, 120, 175), -1)
    cv2.ellipse(img, P(0, .55), (int(r * .28), int(r * .09)), 0, 0, 360, (90, 90, 190), -1)
    img = cv2.GaussianBlur(img, (0, 0), max(1, r / 60))
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)

det, score = FaceDetector(), SpoofScorer()
gold = {}
for name, img in {"centre": cartoon(480, 640, 240, 300, 130), "edge": cartoon(640, 480, 90, 230, 120, seed=1),
                  "phone": cartoon(720, 960, 360, 480, 150, True, 2), "small": cartoon(640, 480, 420, 200, 38, seed=3)}.items():
    cv2.imwrite(str(out / f"{name}.png"), img)
    f = largest(det(img))
    assert f, f"no face found in {name}"
    parts = score.parts(img, f)
    gold[name] = {"face": [f.x, f.y, f.w, f.h, f.score], **parts, "logit": fuse(parts)}
(out / "golden.json").write_text(json.dumps(gold, indent=1))
for k, v in gold.items(): print(k, {a: np.round(b, 3).tolist() for a, b in v.items()})

# The same numbers into the CLIP model must give the same logit on every CPU (see test_same_input_same_logit).
x = ((np.arange(3 * 224 * 224) * 31 % 251) / 250).astype(np.float32).reshape(1, 3, 224, 224)
(out / "fixed_input.json").write_text(json.dumps({"logit": round(float(score.clip.run(None, {"input": x})[0][0]), 4)}))
