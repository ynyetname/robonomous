"""MOTChallenge scoring with the official TrackEval."""

from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np

from robonomous.mot import read_mot, write_mot

# TrackEval uses np.float/np.int/np.bool, which NumPy 2 removed.
for _alias, _type in (("float", float), ("int", int), ("bool", bool)):
    if _alias not in np.__dict__:
        setattr(np, _alias, _type)

# Silence TrackEval's import-time warning.
with contextlib.redirect_stdout(io.StringIO()):
    import trackeval  # noqa: E402

SUMMARY_KEYS = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "FP", "FN", "Recall", "Precision", "IDs", "GT_IDs")


def _summarise(res: dict) -> dict[str, float]:
    hota, clear, ident, count = res["HOTA"], res["CLEAR"], res["Identity"], res["Count"]
    return {
        "HOTA": float(np.mean(hota["HOTA"]) * 100),
        "DetA": float(np.mean(hota["DetA"]) * 100),
        "AssA": float(np.mean(hota["AssA"]) * 100),
        "MOTA": float(clear["MOTA"] * 100),
        "IDF1": float(ident["IDF1"] * 100),
        "IDSW": int(clear["IDSW"]),
        "FP": int(clear["CLR_FP"]),
        "FN": int(clear["CLR_FN"]),
        "Recall": float(clear["CLR_Re"] * 100),
        "Precision": float(clear["CLR_Pr"] * 100),
        "IDs": int(count["IDs"]),
        "GT_IDs": int(count["GT_IDs"]),
    }


def evaluate(
    pred_dir: str | Path,
    gt_root: str | Path,
    sequences: Iterable[str],
    quiet: bool = True,
) -> dict[str, dict[str, float]]:
    """Score ``pred_dir/<seq>.txt`` files; returns metrics per sequence and ``COMBINED``."""
    pred_dir, gt_root = Path(pred_dir), Path(gt_root)
    sequences = list(sequences)
    missing = [s for s in sequences if not (pred_dir / f"{s}.txt").is_file()]
    if missing:
        raise FileNotFoundError(f"No predictions for {missing} in {pred_dir}")

    # Stage 10-column copies where TrackEval expects them (also handles 6-column files).
    with tempfile.TemporaryDirectory() as tmp:
        tracker_dir = Path(tmp) / "robonomous"
        tracker_dir.mkdir()
        for s in sequences:
            write_mot(tracker_dir / f"{s}.txt", read_mot(pred_dir / f"{s}.txt"))

        eval_cfg = trackeval.Evaluator.get_default_eval_config()
        eval_cfg.update(
            USE_PARALLEL=False, PRINT_RESULTS=not quiet, PRINT_CONFIG=False, TIME_PROGRESS=False,
            OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False, DISPLAY_LESS_PROGRESS=True,
        )
        ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
        ds_cfg.update(
            GT_FOLDER=str(gt_root), TRACKERS_FOLDER=tmp, TRACKERS_TO_EVAL=["robonomous"],
            TRACKER_SUB_FOLDER="", OUTPUT_FOLDER=tmp, SKIP_SPLIT_FOL=True, BENCHMARK="MOT17",
            SEQ_INFO={s: None for s in sequences}, PRINT_CONFIG=False,
        )
        metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
                   trackeval.metrics.Identity({"PRINT_CONFIG": False})]
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext():
            results, messages = trackeval.Evaluator(eval_cfg).evaluate(
                [trackeval.datasets.MotChallenge2DBox(ds_cfg)], metrics
            )

    per_seq = results["MotChallenge2DBox"]["robonomous"]
    if not isinstance(per_seq, dict) or "COMBINED_SEQ" not in per_seq:
        raise RuntimeError(f"TrackEval failed: {messages}\n{sink.getvalue()[-2000:]}")
    out = {s: _summarise(per_seq[s]["pedestrian"]) for s in sequences}
    out["COMBINED"] = _summarise(per_seq["COMBINED_SEQ"]["pedestrian"])
    return out


def format_table(results: dict[str, dict[str, float]]) -> str:
    """Render results as a Markdown table."""
    head = "| Sequence | " + " | ".join(SUMMARY_KEYS) + " |"
    sep = "|" + "---|" * (len(SUMMARY_KEYS) + 1)
    lines = [head, sep]
    for name, m in results.items():
        cells = [f"{m[k]:.1f}" if isinstance(m[k], float) else str(m[k]) for k in SUMMARY_KEYS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
