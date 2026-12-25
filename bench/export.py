"""Train the final head on vendor A only and write models/clip_pad_int8.onnx. Runs in CI (needs the CLIP weights).

usage: python -m bench.export <embeddings dir> <feature, e.g. oai9_c13> <C> <out dir> [all|commercial]
"""
import json, sys
from pathlib import Path

import numpy as np
import timm, torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from bench.embed import BACKBONES
from bench.compare import training_sets
from bench.study import fit
from bench.common import load


class ClipPad(torch.nn.Module):
    """RGB 0..1, 224 x 224 -> one spoof logit. Blocks after the chosen layer are dropped."""

    def __init__(self, net, layer, mean, std, w, b):
        super().__init__()
        net.blocks = net.blocks[:layer + 1]
        self.net, self.head = net, torch.nn.Linear(len(w), 1)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1)); self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        with torch.no_grad(): self.head.weight.copy_(torch.from_numpy(w)[None]); self.head.bias.fill_(b)

    def forward(self, x):
        n = self.net
        x = n.patch_embed((x - self.mean) / self.std)
        x = n.norm_pre(n.patch_drop(n._pos_embed(x)))
        for blk in n.blocks: x = blk(x)
        return self.head(torch.cat([x[:, 0], x[:, 1:].mean(1)], 1))[:, 0]


def main():
    folder, feature, C, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
    d = load(folder)
    data = sys.argv[5] if len(sys.argv) > 5 else "all"
    use_aug = data != "commercial"  # the design half preferred no augmentation for this set (bench.compare)
    A = training_sets(d)[data] & np.isin(d["variant"], ["clean", "aug"] if use_aug else ["clean"])
    w, b = fit(d[feature].astype(np.float32), d, A, C)
    key, crop = feature.split("_"); name = key.rstrip("0123456789"); layer = int(key[len(name):])
    net = timm.create_model(BACKBONES[name], pretrained=True, num_classes=0).eval()
    cfg = timm.data.resolve_model_data_config(net)
    timm.layers.set_fused_attn(False)
    for blk in net.blocks: blk.attn.fused_attn = False
    model = ClipPad(net, layer, cfg["mean"], cfg["std"], w, b).eval()
    x = torch.rand(1, 3, 224, 224)
    torch.onnx.export(model, x, str(out / "clip_pad_fp32.onnx"), input_names=["input"], output_names=["logit"], opset_version=17, dynamo=False)
    # reduce_range: 7-bit weights. With 8 bits, x86 CPUs without VNNI overflow a 16-bit sum and the logit moves by about 3.
    quantize_dynamic(str(out / "clip_pad_fp32.onnx"), str(out / "clip_pad_int8.onnx"), weight_type=QuantType.QInt8, per_channel=True, reduce_range=True, op_types_to_quantize=["MatMul", "Gemm"])
    import onnxruntime as ort
    a = [ort.InferenceSession(str(out / f"clip_pad_{k}.onnx"), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0].item() for k in ("fp32", "int8")]
    info = dict(backbone=BACKBONES[name], layer=layer, crop=int(crop[1:]) / 10, C=C, data=data, augmented=use_aug, trained_on=sorted(set(d["dataset"][A].tolist())), torch=float(model(x)), fp32=a[0], int8=a[1], train_clips=int(len(np.unique(d["clip"][A]))),
                size_mb={k: round((out / f"clip_pad_{k}.onnx").stat().st_size / 1e6, 1) for k in ("fp32", "int8")})
    (out / "clip_pad.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info))


if __name__ == "__main__":
    main()
