"""Frozen CLIP embeddings at several depths (runs in CI only). One row per frame and variant.

variant: "clean", "aug" (training vendor) or a stress condition (test vendor).
usage: python -m bench.embed <dataset> <out.npz>
"""
import sys, tempfile, time, zlib
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from bench.conditions import STRESS, augment
from bench.datasets import DATASETS
from bench.extract import MAX_SIDE, collect, frames
from pad.pipeline import FaceDetector, chw, largest, minivision_crop, session, square_crop

CROPS = {"c10": 1.0, "c13": 1.3, "c17": 1.7}
BACKBONES = {"oai": "vit_base_patch32_clip_224.openai", "laion": "vit_base_patch32_clip_224.laion2b"}
LAYERS = (5, 7, 9, 11)
W = {}


def init():
    import timm, torch
    cv2.setNumThreads(1); torch.set_num_threads(1)
    W.update(det=FaceDetector(threads=1), mini=[(session("minifas_v2.onnx", 1), 2.7), (session("minifas_v1se.onnx", 1), 4.0)], nets={}, torch=torch)
    for k, name in BACKBONES.items():
        net = timm.create_model(name, pretrained=True, num_classes=0).eval()
        c = timm.data.resolve_model_data_config(net)
        W["nets"][k] = (net, torch.tensor(c["mean"]).view(1, 3, 1, 1), torch.tensor(c["std"]).view(1, 3, 1, 1))


def shrink(c, size=224):
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if c.shape[0] > size else cv2.INTER_LINEAR)


def rows(img, face):
    torch = W["torch"]
    r = {"scores": np.array([1 - n.run(None, {"input": chw(minivision_crop(img, face, z))})[0][0][1] for n, z in W["mini"]], np.float32)}
    batch = torch.from_numpy(np.concatenate([chw(shrink(square_crop(img, face, z))[:, :, ::-1].copy()) for z in CROPS.values()])) / 255
    for k, (net, mean, std) in W["nets"].items():
        with torch.no_grad():
            feats = net.forward_intermediates((batch - mean) / std, indices=list(LAYERS), return_prefix_tokens=True, norm=False, intermediates_only=True)
        for layer, (patch, cls) in zip(LAYERS, feats):
            z = torch.cat([cls[:, 0], patch.mean((2, 3))], 1).numpy()
            for c, v in zip(CROPS, z): r[f"{k}{layer}_{c}"] = v
    return {k: v.astype(np.float16) for k, v in r.items()}


def work(job):
    path, digest, attack, species, vendor = job
    out, rng = [], np.random.default_rng(zlib.crc32(digest.encode()))
    n = 0
    for i, img in frames(path):
        s = MAX_SIDE / max(img.shape[:2])
        if s < 1: img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        f = largest(W["det"](img))
        if f is None or min(f.w, f.h) < 40: continue
        out.append(((digest, i, attack, species, f.w / img.shape[1], f.w, "clean"), rows(img, f)))
        variants = [("aug", augment(img, rng))] if vendor == "axon" else ([(k, g(img, rng)) for k, g in STRESS.items()] if n % 4 == 0 else [])
        if vendor == "axon": variants.append(("aug", augment(img, rng)))
        for name, v in variants:
            g = largest(W["det"](v))  # the detector has to cope with the condition too
            if g is None: out.append(((digest, i, attack, species, 0.0, 0.0, name + ":noface"), None)); continue
            out.append(((digest, i, attack, species, g.w / img.shape[1], g.w, name), rows(v, g)))
        n += 1
    return out


def main():
    ds, out = sys.argv[1:3]
    t = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        jobs = [(*j, DATASETS[ds][2]) for j in collect(ds, tmp)]
        import timm
        for name in BACKBONES.values(): timm.create_model(name, pretrained=True)  # fill the cache once
        with ProcessPoolExecutor(4, initializer=init) as ex: res = [r for rs in ex.map(work, jobs) for r in rs]
    lost = {}
    for m, r in res:
        if r is None: lost[m[-1]] = lost.get(m[-1], 0) + 1
    res = [(m, r) for m, r in res if r is not None]
    m = np.array([x[0] for x in res], dtype=object)
    names = ("clip", "frame", "attack", "species", "rel_w", "face_px", "variant")
    kinds = (str, int, int, str, float, float, str)
    np.savez_compressed(out, dataset=np.array([ds] * len(m)), **{n: m[:, i].astype(k) for i, (n, k) in enumerate(zip(names, kinds))},
                        **{k: np.stack([r[k] for _, r in res]) for k in res[0][1]})
    print(ds, len(m), "rows, no face after change:", lost, f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
