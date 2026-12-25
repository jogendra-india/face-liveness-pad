"""Fix the square input size of YuNet / YOLOX (both are fully convolutional). usage: in.onnx out.onnx size"""
import sys, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper as nh
src, dst, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = onnx.load(src); g = m.graph
old = g.input[0].type.tensor_type.shape.dim[2].dim_value
cells = {(old // s) ** 2: (size // s) ** 2 for s in (8, 16, 32)}; cells[sum(cells)] = sum(cells.values())
for d in g.input[0].type.tensor_type.shape.dim[2:]: d.dim_value = size
del g.value_info[:]
for o in g.output:
    for d in o.type.tensor_type.shape.dim: d.dim_value = cells.get(d.dim_value, d.dim_value)
used = {i for n in g.node if n.op_type == "Reshape" for i in n.input[1:2]}
def fix(t):
    a = nh.to_array(t)
    if a.dtype == np.int64 and any(int(v) in cells for v in a.flat): t.CopyFrom(nh.from_array(np.array([cells.get(int(v), int(v)) for v in a.flat], np.int64).reshape(a.shape), t.name))
for t in g.initializer:
    if t.name in used: fix(t)
for n in g.node:
    if n.op_type == "Constant" and n.output[0] in used: fix(n.attribute[0].t)
onnx.save(m, dst)
s = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]); print([o.shape for o in s.run(None, {g.input[0].name: np.zeros((1, 3, size, size), np.float32)})])
