"""Convert CrowdHuman train to YOLO labels (full-body boxes) and write a CrowdHuman + MOT17 dataset yaml.

    python scripts/make_crowdhuman_dataset.py --crowdhuman ~/Downloads/CrowdHuman \
        --mot17-yolo ~/.cache/robonomous/yolo_mot17 --out ~/.cache/robonomous/yolo_crowdhuman
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from PIL import Image


def convert(odgt: Path, img_dir: Path, out: Path, max_side: int) -> tuple[int, int]:
    img_out, lbl_out = out / "images", out / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    n_img = n_box = 0
    for line in odgt.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        src = img_dir / f"{rec['ID']}.jpg"
        if not src.is_file():
            continue
        with Image.open(src) as im:
            w, h = im.size
        lines = []
        for g in rec["gtboxes"]:
            if g.get("tag") != "person" or g.get("extra", {}).get("ignore", 0):
                continue  # "mask" = unlabeled crowd region
            x, y, bw, bh = g["fbox"]
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
            if x2 - x1 > 2 and y2 - y1 > 2:
                lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                             f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        dst = img_out / src.name
        if not dst.exists() and max(w, h) > max_side:  # training resizes anyway; saves JPEG decode time
            s = max_side / max(w, h)
            with Image.open(src) as im:
                im.convert("RGB").resize((round(w * s), round(h * s)), Image.BILINEAR).save(dst, quality=95)
        elif not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        (lbl_out / f"{src.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1
        n_box += len(lines)
    return n_img, n_box


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--crowdhuman", required=True, help="folder with annotation_train.odgt and Images/")
    p.add_argument("--mot17-yolo", required=True, help="output of make_yolo_dataset.py")
    p.add_argument("--out", required=True)
    p.add_argument("--max-side", type=int, default=1280, help="downscale larger images (labels are normalised)")
    a = p.parse_args()
    root, mot, out = (Path(v).expanduser().resolve() for v in (a.crowdhuman, a.mot17_yolo, a.out))
    n_img, n_box = convert(root / "annotation_train.odgt", root / "Images", out, a.max_side)
    print(f"crowdhuman: {n_img} images, {n_box} boxes")
    if n_img == 0:
        raise SystemExit(f"No images found in {root / 'Images'}")
    (out / "crowdhuman_mot17.yaml").write_text(
        f"train:\n  - {(out / 'images').as_posix()}\n  - {(mot / 'train' / 'images').as_posix()}\n"
        f"val: {(mot / 'val' / 'images').as_posix()}\nnames:\n  0: person\n"
    )
    print(f"dataset yaml: {out / 'crowdhuman_mot17.yaml'}")


if __name__ == "__main__":
    main()
