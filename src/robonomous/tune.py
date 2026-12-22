"""Random search of tracker and post-processing settings on cached features (never on MOT17-04)."""

from __future__ import annotations

import copy
import json
import math
import random
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from robonomous.config import apply_override
from robonomous.evaluation import evaluate
from robonomous.mot import write_mot
from robonomous.pipeline import extract_features, gt_root, track_features
from robonomous.postprocess import postprocess

SEARCH_SPACE: dict[str, list] = {
    "tracker.track_high_thresh": [0.3, 0.4, 0.5, 0.6, 0.7],
    "tracker.track_low_thresh": [0.1, 0.15, 0.2],
    "tracker.new_track_thresh": [0.4, 0.5, 0.6, 0.7, 0.8],
    "tracker.track_buffer": [30, 60, 90, 120, 180, 240],
    "tracker.match_thresh": [0.6, 0.7, 0.8, 0.9],
    "tracker.proximity_thresh": [0.3, 0.4, 0.5, 0.6, 0.7],
    "tracker.appearance_thresh": [0.15, 0.2, 0.25, 0.3, 0.35, 0.4],
    "tracker.fuse_first_associate": [False, True],
    "postprocess.min_track_len": [0, 5, 10, 20, 30],
    "postprocess.interpolate_max_gap": [0, 10, 20, 40, 60, 90, 120],
    "postprocess.smooth_sigma": [0, 1, 2, 3, 5, 8],
}

_WORKER: dict = {}


def _init_worker(cfg: dict, seqs: list[str]) -> None:
    _WORKER["cfg"] = cfg
    _WORKER["feats"] = {s: extract_features(cfg, s, need_embs=True, verbose=False) for s in seqs}


def _score(cfg: dict, feats: dict) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        for seq, f in feats.items():
            rows = postprocess(track_features(f, cfg), cfg["postprocess"], f.info.width, f.info.height)
            write_mot(Path(tmp) / f"{seq}.txt", rows)
        return evaluate(tmp, gt_root(cfg), list(feats))["COMBINED"]


def _run_trial(overrides: dict) -> tuple[dict, dict]:
    cfg = copy.deepcopy(_WORKER["cfg"])
    for k, v in overrides.items():
        apply_override(cfg, f"{k}={json.dumps(v)}")
    return overrides, _score(cfg, _WORKER["feats"])


def search_space(only: list[str] | None = None) -> dict[str, list]:
    """``SEARCH_SPACE`` restricted to keys starting with any prefix in ``only``."""
    if not only:
        return dict(SEARCH_SPACE)
    space = {k: v for k, v in SEARCH_SPACE.items() if any(k.startswith(p) for p in only)}
    if not space:
        raise KeyError(f"No search keys match {only}")
    return space


def sample_trials(n: int, seed: int, space: dict[str, list] | None = None) -> list[dict]:
    space = space or SEARCH_SPACE
    n = min(n, 1 + math.prod(len(v) for v in space.values()))
    rng = random.Random(seed)
    trials = [{}]  # trial 0 = baseline
    seen = set()
    while len(trials) < n:
        t = {k: rng.choice(v) for k, v in space.items()}
        key = json.dumps(t, sort_keys=True)
        if key not in seen:
            seen.add(key)
            trials.append(t)
    return trials


def tune(cfg: dict, seqs: list[str], trials: int, seed: int, workers: int, log_path: Path,
         only: list[str] | None = None) -> tuple[dict, dict]:
    """Run the search, logging each trial to ``log_path``; returns the best (overrides, metrics)."""
    print(f"Caching features for {seqs} ...")
    for s in seqs:  # build caches before starting workers
        extract_features(cfg, s, need_embs=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best: tuple[dict, dict] | None = None
    plan = sample_trials(trials, seed, search_space(only))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(cfg, seqs)) as pool, \
            open(log_path, "a", encoding="utf-8") as log:
        for i, (ov, m) in enumerate(pool.map(_run_trial, plan), 1):
            log.write(json.dumps({"overrides": ov, "metrics": m}) + "\n")
            log.flush()
            if best is None or m["HOTA"] > best[1]["HOTA"]:
                best = (ov, m)
            print(f"[{i:3d}/{len(plan)}] HOTA {m['HOTA']:.2f} IDF1 {m['IDF1']:.2f} MOTA {m['MOTA']:.2f} "
                  f"| best HOTA {best[1]['HOTA']:.2f} | {time.time() - t0:.0f}s")
    return best
