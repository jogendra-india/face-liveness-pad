import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from bench.conditions import STRESS, augment
from bench.metrics import apcer, auc, bpcer, eer, threshold_at_bpcer, wilson
from pad.decider import Decider
from pad.live import Liveness
from pad.pipeline import CONFIG, MODELS, Face, FaceDetector, SpoofScorer, fuse, largest, minivision_crop, square_crop

GOLD = Path(__file__).parent / "golden"


def face(x=100, w=200):
    return Face(x, 100, w, 250, .9, np.zeros((5, 2)))


def feed(d, logit, n, t=0.0):
    for i in range(n):
        assert d.track(face(), 640, t + i * .033) is None
        r = d.add(logit)
    return r.verdict


@pytest.fixture(scope="module")
def models():
    return FaceDetector(), SpoofScorer()


def test_models_still_give_the_golden_scores(models):
    det, score = models
    for name, g in json.loads((GOLD / "golden.json").read_text()).items():
        img = cv2.imread(str(GOLD / f"{name}.png")); f = largest(det(img))
        assert np.allclose([f.x, f.y, f.w, f.h], g["face"][:4], atol=1.0), name
        assert abs(fuse(score.parts(img, f)) - g["logit"]) < 0.5, name  # rounding by one grey level while resizing moves the logit by up to 0.4


def test_same_input_same_logit(models):
    x = ((np.arange(3 * 224 * 224) * 31 % 251) / 250).astype(np.float32).reshape(1, 3, 224, 224)
    want = json.loads((GOLD / "fixed_input.json").read_text())["logit"]
    assert abs(float(models[1].clip.run(None, {"input": x})[0][0]) - want) < 0.02


def test_int8_weights_cannot_overflow():
    """x86 without VNNI adds two uint8 x int8 products in 16 bits. Weights up to 64 always fit; 127 moved the logit by 3."""
    onnx = pytest.importorskip("onnx")
    w = [onnx.numpy_helper.to_array(t) for t in onnx.load(str(MODELS / CONFIG["clip_model"])).graph.initializer if t.data_type == onnx.TensorProto.INT8 and len(t.dims) == 2]
    assert len(w) > 30 and max(int(np.abs(x.astype(int)).max()) for x in w) <= 64


def test_drawn_faces_are_never_real():
    for p in GOLD.glob("*.png"):
        app = Liveness()
        assert "REAL" not in [app(cv2.imread(str(p)), i * .04)[0].verdict for i in range(8)], p.name


def test_empty_frame_has_no_face():
    d, f = Liveness()(np.zeros((480, 640, 3), np.uint8), 0.0)
    assert f is None and d.verdict == "NO_FACE"


def test_crops_stay_inside_and_have_the_right_size():
    img = np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
    for f in (face(-20), face(500), Face(0, 0, 640, 480, 1, None), Face(300, 440, 60, 80, 1, None)):
        assert minivision_crop(img, f, 4.0).shape == (80, 80, 3)
        s = square_crop(img, f, 1.3); assert s.shape[0] == s.shape[1] == int(max(f.w, f.h) * 1.3)


def test_decider_fails_closed():
    assert feed(Decider(0), -5, 2) == "CHECKING"
    assert feed(Decider(0), -5, 3) == "REAL"
    assert feed(Decider(0), 0, 3) == "NON_REAL"
    assert feed(Decider(0), float("nan"), 3) == "NON_REAL"


def test_a_swapped_face_starts_from_zero():
    d = Decider(0); feed(d, -5, 8)
    assert d.track(face(420), 640, .3) is None
    assert d.add(5).verdict == "CHECKING"


def test_far_face_and_gap():
    d = Decider(0); assert d.track(face(w=60), 640, 0).verdict == "TOO_FAR"
    d = Decider(0); feed(d, -5, 8); d.track(face(), 640, 9); assert d.add(-5).verdict == "CHECKING"


def test_metrics():
    live, att = np.array([-3., -2, -1, 1]), np.array([0., 2, 3, 4])
    worst, table = apcer(att, np.array(["a", "a", "b", "b"]), 1.0)
    assert worst == .5 and table == {"a": .5, "b": 0.0}
    assert bpcer(live, 1.0) == .25 and auc(live, att) == 15 / 16 and eer(live, att)[0] == .25
    assert bpcer(live, threshold_at_bpcer(live, .25)) <= .25
    lo, hi = wilson(0, 52); assert lo == 0 and .06 < hi < .08


def test_conditions_keep_shape():
    img, r = cv2.imread(str(GOLD / "centre.png")), np.random.default_rng(0)
    assert all(f(img, r).shape == img.shape and f(img, r).dtype == np.uint8 for f in STRESS.values())
    assert all(augment(img, r).shape == img.shape for _ in range(20))


def test_config_is_complete():
    assert {"clip_model", "clip_crop", "minifas_weight", "threshold", "min_frames", "window", "hysteresis", "min_face_fraction"} <= set(CONFIG)
