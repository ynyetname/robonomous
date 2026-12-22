"""Convert MOT17 train sequences to a YOLO dataset (MOT17-04 is refused).

    python scripts/make_yolo_dataset.py --mot17-root <MOT17> --out ~/.cache/robonomous/yolo_mot17 \
        --train MOT17-02-FRCNN MOT17-05-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN \
        --val MOT17-09-FRCNN
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

from robonomous.mot import read_seqinfo


def convert(seq_dir: Path, split_dir: Path) -> int:
    info = read_seqinfo(seq_dir)
    gt = np.loadtxt(info.gt_file, delimiter=",", ndmin=2)
    gt = gt[(gt[:, 7] == 1) & (gt[:, 6] == 1)]  # scored pedestrians only
    img_out, lbl_out = split_dir / "images", split_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    n_boxes = 0
    for f in range(1, info.length + 1):
        src = info.frame_path(f)
        stem = f"{info.name}_{f:06d}"
        dst = img_out / f"{stem}{info.img_ext}"
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        rows = gt[gt[:, 0] == f]
        x1 = np.clip(rows[:, 2], 0, info.width)
        y1 = np.clip(rows[:, 3], 0, info.height)
        x2 = np.clip(rows[:, 2] + rows[:, 4], 0, info.width)
        y2 = np.clip(rows[:, 3] + rows[:, 5], 0, info.height)
        ok = ((x2 - x1) > 2) & ((y2 - y1) > 2)
        lines = [
            f"0 {(a + c) / 2 / info.width:.6f} {(b + d) / 2 / info.height:.6f} "
            f"{(c - a) / info.width:.6f} {(d - b) / info.height:.6f}"
            for a, b, c, d in zip(x1[ok], y1[ok], x2[ok], y2[ok])
        ]
        (lbl_out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_boxes += len(lines)
    return n_boxes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mot17-root", required=True, help="folder containing train/")
    p.add_argument("--out", required=True)
    p.add_argument("--train", nargs="+", required=True)
    p.add_argument("--val", nargs="+", required=True)
    a = p.parse_args()
    if any("MOT17-04" in s for s in a.train + a.val):
        raise SystemExit("MOT17-04 is the held-out benchmark sequence; do not train on it.")
    out = Path(a.out).expanduser()
    for split, seqs in (("train", a.train), ("val", a.val)):
        for s in seqs:
            n = convert(Path(a.mot17_root).expanduser() / "train" / s, out / split)
            print(f"{split}: {s} -> {n} boxes")
    (out / "mot17.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: train/images\nval: val/images\nnames:\n  0: person\n"
    )
    print(f"dataset yaml: {out / 'mot17.yaml'}")


if __name__ == "__main__":
    main()
