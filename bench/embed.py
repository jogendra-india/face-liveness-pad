"""Frozen-backbone embeddings for one dataset (runs in CI only). Output: npz with one row per frame.

usage: python -m bench.embed <dataset> <out.npz>
"""
import sys, tempfile, time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from bench.extract import MAX_SIDE, collect, frames
from pad.pipeline import MODELS, FaceDetector, LivenessModels, CarrierDetector, chw, largest, letterbox, minivision_crop, square_crop

CROPS = {"tight": 1.3, "wide": 2.7}
BACKBONES = {"dinov2s": "vit_small_patch14_reg4_dinov2.lvd142m", "clipb32": "vit_base_patch32_clip_224.openai",
             "tinyclip": "hf-hub:timm/vit_medium_patch32_clip_224.tinyclip_laion400m", "mnv4": "mobilenetv4_conv_medium.e500_r256_in1k"}


def penultimate(name):
    """MiniFASNet with the 128-d vector before the classifier as output."""
    m = onnx.load(str(MODELS / name))
    fc = [n for n in m.graph.node if n.op_type in ("Gemm", "MatMul")][-1]
    del m.graph.output[:]
    m.graph.output.append(onnx.helper.make_tensor_value_info(fc.input[0], onnx.TensorProto.FLOAT, None))
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])


def main():
    import timm
    ds, out = sys.argv[1:3]
    torch.set_num_threads(4)
    det, live, car = FaceDetector(threads=4), LivenessModels(threads=4), CarrierDetector(threads=4)
    pen = {k: penultimate(f"{k}.onnx") for k in ("minifas_v2", "minifas_v1se", "facenox_v2se")}
    nets = {}
    for k, name in BACKBONES.items():
        try:
            net = timm.create_model(name, pretrained=True, num_classes=0, **({"img_size": 224} if k == "dinov2s" else {})).eval()
            c = timm.data.resolve_model_data_config(net)
            nets[k] = (net, 224 if k == "dinov2s" else c["input_size"][-1], torch.tensor(c["mean"]).view(1, 3, 1, 1), torch.tensor(c["std"]).view(1, 3, 1, 1))
        except Exception as e:
            print("BACKBONE FAILED", k, type(e).__name__, str(e)[:200], flush=True)
    meta, feats, t = [], {}, time.time()
    with tempfile.TemporaryDirectory() as tmp:
        jobs = collect(ds, tmp)
        for path, digest, attack, species in jobs:
            for i, img in frames(path):
                s = MAX_SIDE / max(img.shape[:2])
                if s < 1: img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                f = largest(det(img))
                if f is None or min(f.w, f.h) < 40: continue
                r = {"scores": np.array([*live(img, f).values(), *car(img, f).values()], np.float32)}
                a, b = chw(minivision_crop(img, f, 2.7)), chw(minivision_crop(img, f, 4.0))
                r["e_v2"] = pen["minifas_v2"].run(None, {"input": np.concatenate([a, a[..., ::-1]])})[0].mean(0)
                r["e_v1se"] = pen["minifas_v1se"].run(None, {"input": np.concatenate([b, b[..., ::-1]])})[0].mean(0)
                x = chw(cv2.resize(square_crop(img, f, 1.5), (128, 128), interpolation=cv2.INTER_AREA)[:, :, ::-1]) / 255
                r["e_fx"] = pen["facenox_v2se"].run(None, {"input": np.concatenate([x, x[..., ::-1]])})[0].mean(0)
                crops = {k: square_crop(img, f, z) for k, z in CROPS.items()} | {"full": letterbox(img, 448)[0]}
                for k, (net, size, mean, std) in nets.items():
                    batch = np.concatenate([chw(cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA if c.shape[0] > size else cv2.INTER_LINEAR)[:, :, ::-1].copy()) for c in crops.values()])
                    with torch.no_grad():
                        x = (torch.from_numpy(batch) / 255 - mean) / std
                        y = net.forward_features(x)
                        z = torch.cat([y[:, 0], y[:, net.num_prefix_tokens:].mean(1)], 1) if y.ndim == 3 else y.mean((2, 3))
                    for c, v in zip(crops, z.numpy()): r[f"{k}_{c}"] = v
                meta.append((digest, i, attack, species, f.w / img.shape[1], f.w))
                for k, v in r.items(): feats.setdefault(k, []).append(np.asarray(v, np.float16).ravel())
    m = np.array(meta, dtype=object)
    np.savez_compressed(out, clip=m[:, 0].astype(str), frame=m[:, 1].astype(int), attack=m[:, 2].astype(int), species=m[:, 3].astype(str),
                        rel_w=m[:, 4].astype(float), face_px=m[:, 5].astype(float), dataset=np.array([ds] * len(m)), **{k: np.stack(v) for k, v in feats.items()})
    print(ds, len(m), "frames", {k: v[0].shape[0] for k, v in feats.items()}, f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
