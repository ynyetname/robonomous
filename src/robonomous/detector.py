"""YOLO person detector, optionally fusing flipped and multi-model passes with WBF."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from robonomous.config import expand


def resolve_weights(name: str, weights_dir: str | Path) -> Path:
    """Return ``name`` if it exists, else ``weights_dir/name`` (downloaded there on first use)."""
    p = expand(name)
    if p.is_file():
        return p
    d = expand(weights_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d / p.name


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0, None)
    ih = np.clip(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0, None)
    inter = iw * ih
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def weighted_box_fusion(passes: list[np.ndarray], iou_thr: float) -> np.ndarray:
    """Fuse ``(N, 6)`` detections from several passes (Solovyev et al., 2021).

    A cluster takes at most one box per pass, so two nearby people seen by the same pass
    are never merged. Fused conf is scaled by the share of passes that found the box.
    """
    n_pass = len(passes)
    boxes = np.concatenate(passes) if passes else np.empty((0, 6), np.float32)
    if len(boxes) == 0:
        return np.empty((0, 6), np.float32)
    src = np.concatenate([np.full(len(p), i) for i, p in enumerate(passes)])
    order = np.argsort(-boxes[:, 4], kind="stable")
    fused = np.empty((len(boxes), 4))
    wsum = np.empty((len(boxes), 4))
    csum = np.empty(len(boxes))
    count = np.empty(len(boxes))
    seen = np.zeros((len(boxes), n_pass), bool)
    k = 0
    for i in order:
        b, c, s = boxes[i, :4], boxes[i, 4], src[i]
        j = -1
        if k:
            ious = _iou(b, fused[:k])
            ious[seen[:k, s]] = 0
            best = int(np.argmax(ious))
            if ious[best] > iou_thr:
                j = best
        if j < 0:
            j, k = k, k + 1
            wsum[j], csum[j], count[j] = 0, 0, 0
        wsum[j] += c * b
        csum[j] += c
        count[j] += 1
        seen[j, s] = True
        fused[j] = wsum[j] / csum[j]
    conf = csum[:k] / count[:k] * np.minimum(count[:k], n_pass) / n_pass
    return np.hstack([fused[:k], conf[:, None], np.zeros((k, 1))]).astype(np.float32)


class Detector:
    def __init__(self, det_cfg: dict, device: str = "0", half: bool = True, weights_dir: str | Path = "weights"):
        from ultralytics import YOLO

        self.cfg = dict(det_cfg)
        self.device = device
        self.half = bool(half) and device != "cpu"
        names = [self.cfg["model"], *(self.cfg.get("extra_models") or [])]
        self.models = [YOLO(str(resolve_weights(n, weights_dir))) for n in names]
        self.flips = [False, True] if self.cfg.get("flip") else [False]

    def _predict(self, model, frame: np.ndarray, flip: bool) -> np.ndarray:
        c = self.cfg
        img = np.ascontiguousarray(frame[:, ::-1]) if flip else frame
        boxes = model.predict(
            img, imgsz=c["imgsz"], conf=c["conf"], iou=c["iou"], classes=c["classes"],
            device=self.device, half=self.half, verbose=False,
        )[0].boxes
        if boxes is None or len(boxes) == 0:
            return np.empty((0, 6), dtype=np.float32)
        out = np.hstack([
            boxes.xyxy.cpu().numpy(),
            boxes.conf.cpu().numpy()[:, None],
            boxes.cls.cpu().numpy()[:, None],
        ]).astype(np.float32)
        if flip:
            w = frame.shape[1]
            out[:, [0, 2]] = w - out[:, [2, 0]]
        return out

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Return ``(N, 6)`` detections for a BGR frame: x1, y1, x2, y2, conf, cls."""
        passes = [self._predict(m, frame, f) for m in self.models for f in self.flips]
        if len(passes) == 1:
            return passes[0]
        return weighted_box_fusion(passes, float(self.cfg.get("fuse_iou", 0.6)))
