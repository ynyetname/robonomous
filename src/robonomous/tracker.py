"""BoT-SORT with CLIP-ReID, built on BoxMOT 16.0.x."""

from __future__ import annotations

from pathlib import Path

import numpy as np

TRACKER_KEYS = (
    "track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer", "match_thresh",
    "proximity_thresh", "appearance_thresh", "cmc_method", "fuse_first_associate", "with_reid",
)


class CachedCMC:
    """Replays precomputed camera-motion warps in place of BoxMOT's CMC."""

    def __init__(self, warps: np.ndarray):
        self.warps = warps
        self.i = 0

    def apply(self, img, dets=None) -> np.ndarray:
        warp = self.warps[self.i]
        self.i += 1
        return warp


def _batched_get_crops(self, xyxys: np.ndarray, img: np.ndarray):
    """BoxMOT ``get_crops`` with one GPU upload per frame; output is identical."""
    import cv2
    import torch

    h, w = img.shape[:2]
    out_h, out_w = self.input_shape
    batch = np.empty((len(xyxys), out_h, out_w, 3), dtype=np.uint8)
    for i, box in enumerate(xyxys):
        x1, y1, x2, y2 = box.round().astype("int")
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        x2, y2 = max(x2, x1 + 1), max(y2, y1 + 1)  # avoid empty crops
        batch[i] = cv2.resize(img[y1:y2, x1:x2], (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    crops = torch.from_numpy(batch[..., ::-1].copy()).to(self.device)  # BGR -> RGB
    crops = crops.permute(0, 3, 1, 2).to(torch.half if self.half else torch.float)
    return (crops / 255.0 - self.mean_array) / self.std_array


def _speed_up(backend):
    import types

    backend.get_crops = types.MethodType(_batched_get_crops, backend)
    return backend


def make_tracker(
    tracker_cfg: dict,
    reid_weights: str | Path,
    device: str = "0",
    half: bool = True,
    frame_rate: int = 30,
    load_reid: bool = True,
):
    """Build ``BotSort``; with ``load_reid=False``, pass embeddings to ``update()``."""
    from boxmot import BotSort

    unknown = set(tracker_cfg) - set(TRACKER_KEYS)
    if unknown:
        raise KeyError(f"Unknown tracker setting(s): {sorted(unknown)}")
    kw = dict(tracker_cfg)
    with_reid = bool(kw.pop("with_reid", True))
    tracker = BotSort(
        reid_weights=Path(reid_weights),
        device=device,
        half=bool(half) and device != "cpu",
        frame_rate=int(frame_rate),
        with_reid=with_reid and load_reid,
        **kw,
    )
    if with_reid and not load_reid:
        tracker.with_reid = True  # embeddings come with each update()
    elif with_reid:
        _speed_up(tracker.model)
    return tracker


def load_reid_model(reid_weights: str | Path, device: str = "0", half: bool = True):
    """Load the ReID model alone, for caching embeddings."""
    from boxmot.reid.core.auto_backend import ReidAutoBackend

    return _speed_up(ReidAutoBackend(weights=Path(reid_weights), device=device,
                                     half=bool(half) and device != "cpu").model)
