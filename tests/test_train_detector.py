import importlib.util
from pathlib import Path

import torch
from ultralytics.utils import tal

_spec = importlib.util.spec_from_file_location(
    "train_detector", Path(__file__).parents[1] / "scripts" / "train_detector.py")
td = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(td)


def _batch(bs=2, anchors=600, n=30):
    g = torch.Generator().manual_seed(0)
    pd_scores = torch.rand(bs, anchors, 1, generator=g)
    pd_bboxes = torch.rand(bs, anchors, 4, generator=g) * 200
    pd_bboxes[..., 2:] = pd_bboxes[..., :2] + 20
    anc = torch.rand(anchors, 2, generator=g) * 220
    gt_labels = torch.zeros(bs, n, 1)
    gt_bboxes = torch.rand(bs, n, 4, generator=g) * 200
    gt_bboxes[..., 2:] = gt_bboxes[..., :2] + 30
    mask = torch.ones(bs, n, 1)
    mask[1, 10:] = 0  # second image has fewer people; the rest is padding
    gt_bboxes[1, 10:] = 0
    return pd_scores, pd_bboxes, anc, gt_labels, gt_bboxes, mask


def test_per_image_assignment_matches_batched():
    assigner = tal.TaskAlignedAssigner(topk=10, num_classes=1)
    args = _batch()
    batched = assigner(*args)
    per_image = td.assign_on_cpu(tal.TaskAlignedAssigner.forward, assigner, *args)
    for a, b in zip(batched, per_image):
        assert a.shape == b.shape
        torch.testing.assert_close(a, b)


def test_patch_routes_crowded_batches_to_cpu(monkeypatch):
    calls = []
    monkeypatch.setattr(tal.TaskAlignedAssigner, "forward", tal.TaskAlignedAssigner.forward)
    monkeypatch.setattr(td, "assign_on_cpu", lambda f, s, *a, **k: calls.append(a[4].shape[1]) or f(s, *a, **k))
    td.patch_assigner(max_boxes=20)
    assigner = tal.TaskAlignedAssigner(topk=10, num_classes=1)
    assigner(*_batch(n=10))
    assigner(*_batch(n=30))
    assert calls == [30]
