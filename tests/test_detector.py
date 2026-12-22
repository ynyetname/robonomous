import types

import numpy as np

from robonomous.detector import Detector, weighted_box_fusion
from robonomous.pipeline import _det_key


def _det(x1, y1, x2, y2, conf):
    return [x1, y1, x2, y2, conf, 0]


def test_wbf_merges_agreeing_boxes():
    a = np.array([_det(0, 0, 10, 20, 0.9)], np.float32)
    b = np.array([_det(2, 0, 12, 20, 0.6)], np.float32)
    out = weighted_box_fusion([a, b], iou_thr=0.5)
    assert len(out) == 1
    np.testing.assert_allclose(out[0, 0], (0 * 0.9 + 2 * 0.6) / 1.5, rtol=1e-5)
    np.testing.assert_allclose(out[0, 4], 0.75, rtol=1e-5)


def test_wbf_downweights_boxes_found_by_one_pass():
    a = np.array([_det(0, 0, 10, 20, 0.8)], np.float32)
    out = weighted_box_fusion([a, np.empty((0, 6), np.float32)], iou_thr=0.5)
    np.testing.assert_allclose(out[0, 4], 0.4, rtol=1e-5)


def test_wbf_never_merges_two_boxes_from_one_pass():
    a = np.array([_det(0, 0, 10, 20, 0.9), _det(1, 0, 11, 20, 0.8)], np.float32)
    b = np.array([_det(0, 0, 10, 20, 0.9)], np.float32)
    assert len(weighted_box_fusion([a, b], iou_thr=0.5)) == 2


def test_flipped_pass_maps_boxes_back():
    class FakeModel:
        def predict(self, img, **kw):  # one box at the left edge of the image it is given
            return [types.SimpleNamespace(boxes=_Boxes([[0, 5, 10, 25]], [0.9]))]

    det = Detector.__new__(Detector)
    det.cfg = {"imgsz": 640, "conf": 0.1, "iou": 0.7, "classes": [0]}
    det.device, det.half = "cpu", False
    frame = np.zeros((100, 200, 3), np.uint8)
    np.testing.assert_allclose(det._predict(FakeModel(), frame, flip=True)[0, :4], [190, 5, 200, 25])


def test_default_cache_key_is_unchanged():
    cfg = {"model": "yolo26x.pt", "imgsz": 1280, "conf": 0.1, "iou": 0.7,
           "flip": False, "extra_models": [], "fuse_iou": 0.6}
    assert _det_key(cfg) == "yolo26x_s1280_c0.1_n0.7"
    cfg.update(flip=True, extra_models=["yolo11x.pt"])
    assert _det_key(cfg) == "yolo26x_s1280_c0.1_n0.7+yolo11x_flip_f0.6"


class _T:
    def __init__(self, v):
        self.v = np.array(v, np.float32)

    def cpu(self):
        return self

    def numpy(self):
        return self.v


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy, self.conf, self.cls = _T(xyxy), _T(conf), _T([0] * len(conf))

    def __len__(self):
        return len(self.conf.v)
