"""Fine-tune YOLO on MOT17 and copy the best checkpoint to <weights-dir>/<name>.pt.

    python scripts/train_detector.py --data ~/.cache/robonomous/yolo_mot17/mot17.yaml \
        --model ~/.cache/robonomous/weights/yolo26m.pt --name yolo26m_mot17 --epochs 10 --batch 2
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="dataset yaml from make_yolo_dataset.py or make_crowdhuman_dataset.py")
    p.add_argument("--model", required=True, help="COCO-pretrained starting weights")
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--project", default="~/.cache/robonomous/train")
    p.add_argument("--weights-dir", default="~/.cache/robonomous/weights")
    p.add_argument("--resume", action="store_true", help="continue the interrupted run <project>/<name>")
    a = p.parse_args()

    from ultralytics import YOLO

    if a.resume:
        last = Path(a.project).expanduser() / a.name / "weights" / "last.pt"
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(str(Path(a.model).expanduser()))
        _train(model, a)
    best = Path(model.trainer.best)
    out = Path(a.weights_dir).expanduser() / f"{a.name}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out)
    print(f"best checkpoint: {best} -> {out}")


def _train(model, a) -> None:
    model.train(
        data=str(Path(a.data).expanduser()),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        project=str(Path(a.project).expanduser()),
        name=a.name,
        exist_ok=True,
        single_cls=True,
        close_mosaic=max(1, a.epochs // 5),  # no mosaic in the last 20%
        patience=max(5, a.epochs // 3),
        seed=0,
        deterministic=False,
        plots=False,
    )


if __name__ == "__main__":
    main()
