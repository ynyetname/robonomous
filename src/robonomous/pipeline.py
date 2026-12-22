"""MOT17 pipeline: cached detections, embeddings and warps -> BoT-SORT -> post-processing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from robonomous.config import expand
from robonomous.detector import Detector, resolve_weights
from robonomous.mot import SequenceInfo, read_seqinfo, tracks_to_rows
from robonomous.postprocess import postprocess
from robonomous.tracker import CachedCMC, load_reid_model, make_tracker


@dataclass
class SequenceFeatures:
    info: SequenceInfo
    dets: list[np.ndarray]           # per frame (N, 6): x1, y1, x2, y2, conf, cls
    embs: list[np.ndarray] | None    # per frame (N, D) ReID embeddings
    warps: np.ndarray | None         # (T, 2, 3) camera-motion warps


def sequence_dir(cfg: dict, seq: str) -> Path:
    d = cfg["data"]
    return expand(d["mot17_root"]) / d["split"] / seq


def gt_root(cfg: dict) -> Path:
    return expand(cfg["data"]["mot17_root"]) / cfg["data"]["split"]


def _cache_paths(cfg: dict, info: SequenceInfo, det_key: str) -> tuple[Path, Path, Path]:
    root = expand(cfg["runtime"]["cache_dir"]) / info.name
    reid_key = f"{Path(cfg['reid']['weights']).stem}_m{cfg['reid']['min_conf']}"
    return (
        root / f"dets_{det_key}.npz",
        root / f"embs_{det_key}_{reid_key}.npy",
        root / f"cmc_{cfg['tracker']['cmc_method']}.npy",
    )


def _det_key(det_cfg: dict) -> str:
    key = f"{Path(det_cfg['model']).stem}_s{det_cfg['imgsz']}_c{det_cfg['conf']}_n{det_cfg['iou']}"
    extra = det_cfg.get("extra_models") or []
    key += "".join(f"+{Path(m).stem}" for m in extra)
    if det_cfg.get("flip"):
        key += "_flip"
    if extra or det_cfg.get("flip"):
        key += f"_f{det_cfg.get('fuse_iou', 0.6)}"
    return key


def extract_features(cfg: dict, seq: str, need_embs: bool = True, verbose: bool = True) -> SequenceFeatures:
    """Load cached features for ``seq``, computing whatever is missing."""
    info = read_seqinfo(sequence_dir(cfg, seq))
    rt, det_cfg = cfg["runtime"], cfg["detection"]
    det_file, emb_file, cmc_file = _cache_paths(cfg, info, _det_key(det_cfg))
    det_file.parent.mkdir(parents=True, exist_ok=True)
    cmc_method = cfg["tracker"]["cmc_method"]

    have_dets, have_embs = det_file.is_file(), emb_file.is_file() or not need_embs
    have_cmc = cmc_file.is_file() or not cmc_method

    if not (have_dets and have_embs and have_cmc):
        detector = None if have_dets else Detector(det_cfg, rt["device"], rt["half"], rt["weights_dir"])
        reid = None if have_embs else load_reid_model(
            resolve_weights(cfg["reid"]["weights"], rt["weights_dir"]), rt["device"], rt["half"])
        cmc = None
        if not have_cmc:
            from boxmot.motion.cmc import get_cmc_method
            cmc = get_cmc_method(cmc_method)()
        cached = _load_dets(det_file, info.length) if have_dets else None

        dets_all, embs_all, warps = [], [], []
        t0 = time.time()
        for f in range(1, info.length + 1):
            frame = cv2.imread(str(info.frame_path(f)))
            if frame is None:
                raise FileNotFoundError(f"Could not read {info.frame_path(f)}")
            dets = cached[f - 1] if cached is not None else detector(frame)
            dets_all.append(dets)
            if reid is not None:
                embs_all.append(_embed(reid, dets, frame, float(cfg["reid"]["min_conf"])))
            if cmc is not None:
                warps.append(cmc.apply(frame, dets).astype(np.float32))
            if verbose and (f % 100 == 0 or f == info.length):
                print(f"  [{info.name}] features {f}/{info.length} ({f / (time.time() - t0):.1f} fps)")

        if not have_dets:
            _save_dets(det_file, dets_all)
        if reid is not None:
            dim = max((e.shape[1] for e in embs_all), default=0)
            np.save(emb_file, np.concatenate(
                [e if e.shape[1] == dim else np.zeros((len(e), dim), np.float16) for e in embs_all]))
        if cmc is not None:
            np.save(cmc_file, np.stack(warps))

    dets = _load_dets(det_file, info.length)
    embs = None
    if need_embs:
        flat = np.load(emb_file, mmap_mode="r")  # shared by tuning workers
        splits = np.cumsum([len(d) for d in dets])[:-1]
        embs = np.split(flat, splits)
    warps = np.load(cmc_file) if cmc_method else None
    return SequenceFeatures(info=info, dets=dets, embs=embs, warps=warps)


def _embed(reid, dets: np.ndarray, frame: np.ndarray, min_conf: float) -> np.ndarray:
    """ReID embeddings for ``dets``; rows below ``min_conf`` stay zero."""
    keep = dets[:, 4] >= min_conf
    if not keep.any():
        return np.zeros((len(dets), 0), np.float16)
    feats = reid.get_features(dets[keep, :4], frame)
    out = np.zeros((len(dets), feats.shape[1]), np.float16)
    out[keep] = feats
    return out


def _save_dets(path: Path, dets: list[np.ndarray]) -> None:
    frame_idx = np.concatenate([np.full(len(d), i, np.int32) for i, d in enumerate(dets)])
    np.savez(path, frame=frame_idx, boxes=np.concatenate(dets).astype(np.float32))


def _load_dets(path: Path, length: int) -> list[np.ndarray]:
    z = np.load(path)
    frame, boxes = z["frame"], z["boxes"]
    return [boxes[frame == i] for i in range(length)]


def track_features(feats: SequenceFeatures, cfg: dict) -> np.ndarray:
    """Run BoT-SORT on cached features; returns raw MOT rows."""
    info, rt = feats.info, cfg["runtime"]
    tracker = make_tracker(cfg["tracker"], resolve_weights(cfg["reid"]["weights"], rt["weights_dir"]),
                           rt["device"], rt["half"], info.frame_rate, load_reid=False)
    if feats.warps is not None:
        tracker.cmc = CachedCMC(feats.warps)
    use_embs = bool(cfg["tracker"].get("with_reid", True))
    if use_embs and feats.embs is None:
        raise ValueError("tracker.with_reid is true but features were extracted without embeddings")
    if use_embs and cfg["tracker"]["track_high_thresh"] < cfg["reid"]["min_conf"]:
        raise ValueError(f"tracker.track_high_thresh ({cfg['tracker']['track_high_thresh']}) is below "
                         f"reid.min_conf ({cfg['reid']['min_conf']}): some matched detections would have "
                         f"no embedding. Lower reid.min_conf.")
    canvas = np.zeros((info.height, info.width, 3), np.uint8)  # BoxMOT only reads the shape
    rows = []
    for i, dets in enumerate(feats.dets):
        embs = feats.embs[i].astype(np.float32) if use_embs else None
        out = tracker.update(dets, canvas, embs)
        rows.append(tracks_to_rows(i + 1, out))
    return np.vstack(rows) if rows else np.empty((0, 7))


def run_sequence(cfg: dict, seq: str, verbose: bool = True) -> tuple[np.ndarray, SequenceInfo]:
    """Track and post-process one sequence."""
    feats = extract_features(cfg, seq, need_embs=cfg["tracker"].get("with_reid", True), verbose=verbose)
    raw = track_features(feats, cfg)
    rows = postprocess(raw, cfg["postprocess"], feats.info.width, feats.info.height)
    return rows, feats.info
