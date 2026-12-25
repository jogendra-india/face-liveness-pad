"""Download one dataset, score every clip with every candidate model, write numbers only (no images).

usage: python -m bench.extract <dataset> <out.csv.gz> [--candidates]
"""
import argparse, hashlib, tarfile, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bench.datasets import DATASETS, MEDIA, VIDEO
from pad.pipeline import CarrierDetector, FaceDetector, LivenessModels, largest, signal_features, square_crop

BURSTS, BURST_LEN, MAX_SIDE = 4, 3, 1280
CANDIDATES = {"dinov2_s": "nguyenkhoa/dinov2_Liveness_detection_v2.2.3", "mobilevitv2": "nguyenkhoa/mobilevitv2_Liveness_detection_v1.0",
              "vit_b": "nguyenkhoa/vit_Liveness_detection_v1.0"}
W = {}


def init(candidates):
    cv2.setNumThreads(1)
    W.update(det=FaceDetector(threads=1), live=LivenessModels(threads=1), car=CarrierDetector(threads=1), cand={})
    if candidates:
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        torch.set_num_threads(1)
        for k, repo in CANDIDATES.items():
            W["cand"][k] = (AutoImageProcessor.from_pretrained(repo), AutoModelForImageClassification.from_pretrained(repo).eval())


def frames(path):
    if not VIDEO.search(path):
        img = cv2.imread(path)
        if img is not None:
            yield 0, img
        return
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = {int(s) + k for s in np.linspace(n * 0.08, max(n * 0.92 - BURST_LEN, n * 0.08), BURSTS) for k in range(BURST_LEN)}
    for i in range(max(want, default=0) + 1):
        if not cap.grab():
            break
        if i in want:
            ok, img = cap.retrieve()
            if ok:
                yield i, img
    cap.release()


def candidate_scores(img, face):
    import torch
    out = {}
    for k, (proc, net) in W["cand"].items():
        rgb = [square_crop(img, face, s)[:, :, ::-1].copy() for s in (1.0, 1.4)]
        with torch.no_grad():
            p = torch.softmax(net(**proc(images=rgb, return_tensors="pt")).logits, 1)[:, 1].numpy()
        out[f"{k}_x1.0"], out[f"{k}_x1.4"] = float(p[0]), float(p[1])
    return out


def work(job):
    path, digest, attack, species, ds = job
    rows = []
    base = dict(dataset=ds, clip=digest, video=bool(VIDEO.search(path)), attack=attack, species=species)
    try:
        for i, img in frames(path):
            s = MAX_SIDE / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            face = largest(W["det"](img))
            if face is None or min(face.w, face.h) < 40:
                rows.append({**base, "frame": i, "face": 0}); continue
            rows.append({**base, "frame": i, "face": face.score, "rel_w": face.w / img.shape[1], "face_px": face.w,
                         "luma": float(img.mean()), **W["live"](img, face), **W["car"](img, face), **signal_features(img, face),
                         **candidate_scores(img, face)})
    except Exception as e:  # one unreadable clip must not hide the rest, but it is reported
        print("CLIP ERROR", digest, type(e).__name__, e, flush=True)
    return rows or [{**base, "frame": -1, "face": 0}]


def collect(name, tmp):
    """Download a dataset into tmp; return [(path, content hash, is_attack, species)] without exact duplicates."""
    from huggingface_hub import snapshot_download
    repo, _, _, label = DATASETS[name]
    only = {"axon_selfies": ["Selfies/*"]}.get(name)
    root = Path(snapshot_download(repo, repo_type="dataset", local_dir=tmp, max_workers=8, allow_patterns=only))
    for arc in list(root.rglob("*.tar*")) + list(root.rglob("*.gz")):
        if arc.exists() and tarfile.is_tarfile(arc):
            with tarfile.open(arc) as tf: tf.extractall(arc.parent / arc.name.split(".")[0], filter="data")
            arc.unlink()
    jobs, seen, dup = [], set(), 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if not p.is_file() or not MEDIA.search(rel) or rel.startswith("."): continue
        lab = label(rel)
        if not lab: continue
        digest = hashlib.sha1(p.read_bytes()).hexdigest()[:16]
        if digest in seen: dup += 1; continue
        seen.add(digest); jobs.append((str(p), digest, *lab))
    assert jobs, "no media found: " + str([q.name for q in root.iterdir()])
    print(name, len(jobs), "clips,", dup, "exact duplicates dropped", flush=True)
    return jobs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dataset"); ap.add_argument("out"); ap.add_argument("--candidates", action="store_true")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        jobs, t = [(*j, a.dataset) for j in collect(a.dataset, tmp)], time.time()
        with ProcessPoolExecutor(4, initializer=init, initargs=(a.candidates,)) as ex:
            df = pd.DataFrame([r for rows in ex.map(work, jobs) for r in rows])
    df.to_csv(a.out, index=False, float_format="%.5g")
    print(f"rows {len(df)} with face {(df.face > 0).mean():.1%} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
