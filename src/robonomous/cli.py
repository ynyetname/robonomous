"""Robonomous command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import time

import yaml

from robonomous.config import expand, load_config


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set detection.imgsz=1280 (repeatable)")


def _load(args) -> dict:
    cfg = load_config(args.config, args.overrides)
    if str(cfg["runtime"]["device"]).lower() == "cpu":
        # Hide GPUs before torch starts, or BoxMOT fails to load the CUDA-saved ReID weights.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        cfg["runtime"]["half"] = False
    return cfg


def cmd_track(args) -> int:
    from robonomous.evaluation import evaluate, format_table
    from robonomous.mot import write_mot
    from robonomous.pipeline import gt_root, run_sequence
    from robonomous.visualize import render_sequence

    cfg = _load(args)
    seqs = args.seq or cfg["data"]["sequences"]
    name = args.name or time.strftime("run-%Y%m%d-%H%M%S")
    out_dir = expand(cfg["runtime"]["output_dir"]) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    for seq in seqs:
        t0 = time.time()
        rows, info = run_sequence(cfg, seq)
        write_mot(out_dir / f"{seq}.txt", rows)
        print(f"{seq}: {len(rows)} boxes, {len(set(rows[:, 1].astype(int))) if len(rows) else 0} IDs "
              f"-> {out_dir / (seq + '.txt')} ({time.time() - t0:.1f}s)")
        if args.video or cfg["video"].get("write"):
            print(f"  video -> {render_sequence(info, rows, out_dir / f'{seq}.mp4', cfg['video']['codec'])}")

    if args.eval:
        res = evaluate(out_dir, gt_root(cfg), seqs)
        table = format_table(res)
        (out_dir / "metrics.md").write_text(table + "\n", encoding="utf-8")
        (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(table)
    return 0


def cmd_eval(args) -> int:
    from robonomous.evaluation import evaluate, format_table
    from robonomous.pipeline import gt_root

    cfg = _load(args)
    seqs = args.seq or cfg["data"]["sequences"]
    print(format_table(evaluate(args.pred_dir, gt_root(cfg), seqs)))
    return 0


def cmd_tune(args) -> int:
    from robonomous.tune import tune

    cfg = _load(args)
    seqs = args.seq or cfg["data"]["sequences"]
    log = expand(cfg["runtime"]["output_dir"]) / "tune" / f"{args.name}.jsonl"
    overrides, metrics = tune(cfg, seqs, args.trials, args.seed, args.workers, log, args.only)
    print(f"\nBest on {seqs}: HOTA {metrics['HOTA']:.2f} IDF1 {metrics['IDF1']:.2f} MOTA {metrics['MOTA']:.2f}")
    print("Overrides:", " ".join(f"--set {k}={json.dumps(v)}" for k, v in overrides.items()) or "(baseline)")
    print(f"All trials: {log}")
    return 0


def cmd_demo(args) -> int:
    from robonomous.demo import run_demo

    cfg = _load(args)
    n = run_demo(cfg, args.source, args.output, show=not args.no_show, emit_json=not args.no_json,
                 max_frames=args.max_frames)
    print(f"Processed {n} frames")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="robonomous", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("track", help="track MOT17 sequences and write MOT-format results")
    _common(t)
    t.add_argument("--seq", nargs="+", help="sequence folder names (default: data.sequences)")
    t.add_argument("--name", help="run name; results go to <output_dir>/<name>/")
    t.add_argument("--eval", action="store_true", help="score the run with TrackEval afterwards")
    t.add_argument("--video", action="store_true", help="also render annotated videos")
    t.set_defaults(func=cmd_track)

    e = sub.add_parser("eval", help="score a folder of <sequence>.txt files with TrackEval")
    _common(e)
    e.add_argument("--pred-dir", required=True)
    e.add_argument("--seq", nargs="+")
    e.set_defaults(func=cmd_eval)

    u = sub.add_parser("tune", help="random-search tracker/post-processing settings on cached features")
    _common(u)
    u.add_argument("--seq", nargs="+")
    u.add_argument("--trials", type=int, default=60)
    u.add_argument("--seed", type=int, default=0)
    u.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    u.add_argument("--name", default="tune")
    u.add_argument("--only", nargs="+", metavar="PREFIX",
                   help="search only keys with these prefixes, e.g. postprocess.")
    u.set_defaults(func=cmd_tune)

    d = sub.add_parser("demo", help="live tracking on a webcam index or video file")
    _common(d)
    d.add_argument("--source", default="0", help="webcam index or video path (default: 0)")
    d.add_argument("--output", help="optional annotated output video path")
    d.add_argument("--no-show", action="store_true", help="do not open a preview window")
    d.add_argument("--no-json", action="store_true", help="do not print per-frame JSON")
    d.add_argument("--max-frames", type=int)
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
