"""Fine-tune YOLO on MOT17 (or CrowdHuman + MOT17) and copy the best checkpoint to <weights-dir>/<name>.pt.

    python scripts/train_detector.py --data ~/.cache/robonomous/yolo_mot17/mot17.yaml \
        --model ~/.cache/robonomous/weights/yolo26m.pt --name yolo26m_mot17 --epochs 10 --batch 2

On a 6 GB GPU, CrowdHuman mosaics with ~1000 people make the label assigner run out of memory;
use --mem-fraction 0.85 --cpu-assign-boxes 250.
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
    p.add_argument("--mem-fraction", type=float, default=0.0,
                   help="cap PyTorch GPU memory to this share of VRAM, so it never spills into slow shared memory")
    p.add_argument("--cpu-assign-boxes", type=int, default=0,
                   help="run label assignment on CPU for batches with more boxes per image than this (0 = off)")
    a = p.parse_args()

    from ultralytics import YOLO

    if a.mem_fraction:
        import torch

        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    if a.cpu_assign_boxes:
        patch_assigner(a.cpu_assign_boxes)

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


def assign_on_cpu(forward, self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra):
    """Run ``forward`` (TaskAlignedAssigner) on CPU one image at a time; same result, no GPU memory spike."""
    import torch

    dev, n = pd_scores.device, gt_bboxes.shape[1]
    last = mask_gt.squeeze(-1).bool().mul(torch.arange(1, n + 1, device=dev)).amax(1).clamp_(min=1).tolist()
    anc = anc_points.cpu()
    outs = [
        forward(self, pd_scores[i : i + 1].cpu(), pd_bboxes[i : i + 1].cpu(), anc, gt_labels[i : i + 1, :k].cpu(),
                gt_bboxes[i : i + 1, :k].cpu(), mask_gt[i : i + 1, :k].cpu(),
                **{key: v[i : i + 1].cpu() for key, v in extra.items()})
        for i, k in enumerate(last)
    ]
    return tuple(torch.cat([o[j] for o in outs]).to(dev) for j in range(len(outs[0])))


def patch_assigner(max_boxes: int) -> None:
    """Send crowded batches, and any that run out of GPU memory, through :func:`assign_on_cpu`."""
    import torch
    from ultralytics.utils import tal

    forward = tal.TaskAlignedAssigner.forward

    def patched(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, **extra):
        args = (pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt)
        if gt_bboxes.shape[1] <= max_boxes:
            try:
                return forward(self, *args, **extra)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
        return assign_on_cpu(forward, self, *args, **extra)

    tal.TaskAlignedAssigner.forward = patched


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
