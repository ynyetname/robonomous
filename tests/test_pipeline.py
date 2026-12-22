import numpy as np
import pytest

from robonomous.pipeline import _embed, _load_dets, _save_dets


class FakeReID:
    def __init__(self):
        self.calls = []

    def get_features(self, xyxy, frame):
        self.calls.append(len(xyxy))
        return np.ones((len(xyxy), 4), np.float32)


def test_embed_skips_low_confidence_detections():
    dets = np.array([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.1, 0], [0, 0, 10, 10, 0.5, 0]], np.float32)
    reid = FakeReID()
    out = _embed(reid, dets, None, min_conf=0.3)
    assert reid.calls == [2]
    np.testing.assert_array_equal(out[:, 0], [1, 0, 1])


def test_embed_with_nothing_above_threshold():
    dets = np.array([[0, 0, 10, 10, 0.1, 0]], np.float32)
    assert _embed(FakeReID(), dets, None, min_conf=0.3).shape == (1, 0)


def test_detection_cache_roundtrip_keeps_empty_frames(tmp_path):
    frames = [np.array([[1, 2, 3, 4, 0.9, 0]], np.float32), np.empty((0, 6), np.float32),
              np.array([[5, 6, 7, 8, 0.5, 0], [1, 1, 2, 2, 0.4, 0]], np.float32)]
    p = tmp_path / "dets.npz"
    _save_dets(p, frames)
    back = _load_dets(p, 3)
    assert [len(b) for b in back] == [1, 0, 2]
    for a, b in zip(frames, back):
        np.testing.assert_array_equal(a, b)


def test_track_high_below_reid_floor_is_rejected(mot_sequence):
    from robonomous.config import load_config
    from robonomous.mot import read_seqinfo
    from robonomous.pipeline import SequenceFeatures, track_features

    info = read_seqinfo(mot_sequence["root"] / mot_sequence["seq"])
    feats = SequenceFeatures(info=info, dets=[np.empty((0, 6), np.float32)], embs=[np.empty((0, 4), np.float16)],
                             warps=None)
    cfg = load_config(overrides=["tracker.track_high_thresh=0.2", "reid.min_conf=0.3", "runtime.device=cpu"])
    with pytest.raises(ValueError, match="min_conf"):
        track_features(feats, cfg)
