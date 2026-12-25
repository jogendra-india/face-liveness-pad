"""Convert the upstream Minivision checkpoints to ONNX.

usage: export_minifasnet.py <Silent-Face-Anti-Spoofing checkout> <out dir>
Softmax is added to the graph; the output is [print, live, replay] probabilities. Input: BGR, 0-255, NCHW.
"""
import sys
from collections import OrderedDict
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, torch
src, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(src))
from src.model_lib.MiniFASNet import MiniFASNetV1SE, MiniFASNetV2  # noqa: E402

class Prob(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): return torch.softmax(self.m(x), 1)

for ckpt, cls, name in (("2.7_80x80_MiniFASNetV2.pth", MiniFASNetV2, "minifas_v2"), ("4_0_0_80x80_MiniFASNetV1SE.pth", MiniFASNetV1SE, "minifas_v1se")):
    sd = torch.load(src / "resources/anti_spoof_models" / ckpt, map_location="cpu", weights_only=True)
    m = cls(conv6_kernel=(5, 5)); m.load_state_dict(OrderedDict((k.removeprefix("module."), v) for k, v in sd.items())); m = Prob(m).eval()
    x = torch.rand(2, 3, 80, 80) * 255; f = out / f"{name}.onnx"
    torch.onnx.export(m, x, str(f), input_names=["input"], output_names=["prob"], opset_version=17, dynamo=False, dynamic_axes={"input": {0: "n"}, "prob": {0: "n"}})
    onnx.checker.check_model(str(f))
    d = np.abs(ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0] - m(x).detach().numpy()).max()
    assert d < 1e-4, d
    print(name, f.stat().st_size, "max diff", d)
