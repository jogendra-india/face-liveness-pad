"""Score one dataset with the shipping pipeline (same models, crops and fusion as the app). Writes numbers, never images.

usage: python -m bench.extract <dataset> <out.csv.gz>
Videos: 4 bursts of 3 consecutive frames. One burst is what the app needs for its first verdict.
"""
import hashlib, os, sys, tarfile, tempfile, time, zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from bench.conditions import STRESS
from bench.datasets import DATASETS, MEDIA, VIDEO
from pad.pipeline import FaceDetector, SpoofScorer, fuse, largest, session

BURSTS, BURST_LEN, MAX_SIDE = 4, 3, 1280
W = {}


def init():
    cv2.setNumThreads(1)
    W.update(det=FaceDetector(threads=1), score=SpoofScorer(threads=1))
    # EXTRA_MODELS="name=file.onnx ..." scores other CLIP heads on exactly the same crops.
    W["extra"] = {k: session(f, 1) for k, f in (x.split("=") for x in os.environ.get("EXTRA_MODELS", "").split())}


def frames(path):
    if not VIDEO.search(path):
        img = cv2.imread(path)
        if img is not None: yield 0, img
        return
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = {int(s) + k for s in np.linspace(n * 0.08, max(n * 0.92 - BURST_LEN, n * 0.08), BURSTS) for k in range(BURST_LEN)}
    for i in range(max(want, default=0) + 1):
        if not cap.grab(): break
        if i in want:
            ok, img = cap.retrieve()
            if ok: yield i, img
    cap.release()


def work(job):
    path, digest, attack, species, ds = job
    base, rows, rng = dict(dataset=ds, sha=digest, video=bool(VIDEO.search(path)), attack=attack, species=species), [], np.random.default_rng(zlib.crc32(digest.encode()))
    for n, (i, img) in enumerate(frames(path)):
        s = MAX_SIDE / max(img.shape[:2])
        if s < 1: img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        # Stress conditions are applied to the first burst only, to keep the run short.
        for name, pic in [("clean", img)] + ([(k, f(img, rng)) for k, f in STRESS.items()] if n < BURST_LEN else []):
            face = largest(W["det"](pic))
            r = {**base, "frame": i, "burst": n // BURST_LEN, "condition": name, "face": face.score if face else 0.0}
            if face:
                p = W["score"].parts(pic, face)
                assert not p.keys() & r.keys(), "a score would overwrite " + str(p.keys() & r.keys())
                extra = {f"clip_{k}": W["score"].clip_logit(pic, face, m) for k, m in W["extra"].items()}
                r.update(rel_w=face.w / img.shape[1], frac=face.w / min(img.shape[:2]), luma=float(pic.mean()), **p, **extra, logit=fuse(p))
            rows.append(r)
    if not rows: print("UNREADABLE", digest, flush=True)
    return rows


def fetch(repo, file, tmp):
    """Download one file; returns its name when it stays damaged."""
    from huggingface_hub import hf_hub_download
    for attempt in range(4):
        try:
            hf_hub_download(repo, file, repo_type="dataset", local_dir=tmp)
            return None
        except (RuntimeError, OSError) as e:  # includes network errors
            print("retry", file, str(e)[:150], flush=True); time.sleep(3 * attempt)
    return file


def collect(name, tmp):
    """Download a dataset into tmp; return [(path, content hash, is_attack, species)] without exact duplicates."""
    from huggingface_hub import HfApi
    repo, _, _, label = DATASETS[name]
    api, root = HfApi(), Path(tmp)
    want = {"axon_selfies": "Selfies/"}.get(name, "")
    files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith(want)]
    with ThreadPoolExecutor(8) as ex: bad = [f for f in ex.map(lambda f: fetch(repo, f, tmp), files) if f]
    # A few files are published with a wrong size. They are left out and named, never used half-read.
    for f in bad: print("LEFT OUT, damaged at the source:", f, flush=True)
    assert len(bad) <= 0.2 * len(files), f"{len(bad)} of {len(files)} files could not be downloaded"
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
    ds, out = sys.argv[1:3]
    with tempfile.TemporaryDirectory() as tmp:
        jobs, t = [(*j, ds) for j in collect(ds, tmp)], time.time()
        with ProcessPoolExecutor(4, initializer=init) as ex: df = pd.DataFrame([r for rows in ex.map(work, jobs) for r in rows])
    df.to_csv(out, index=False, float_format="%.5g")
    print(f"rows {len(df)}, face found {(df.face > 0).mean():.1%}, {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
