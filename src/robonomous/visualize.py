"""Track drawing and video rendering."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from robonomous.mot import SequenceInfo


def color_for_id(track_id: int) -> tuple[int, int, int]:
    """Deterministic BGR colour per track ID."""
    rng = np.random.default_rng(int(track_id))
    return tuple(int(c) for c in rng.integers(64, 256, size=3))


def draw_tracks(frame: np.ndarray, rows: np.ndarray, info_text: str | None = None) -> np.ndarray:
    """Draw one frame's MOT rows onto ``frame`` in place."""
    for r in rows:
        tid = int(r[1])
        x1, y1 = int(r[2]), int(r[3])
        x2, y2 = int(r[2] + r[4]), int(r[3] + r[5])
        color = color_for_id(tid)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"ID {tid}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    if info_text:
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return frame


def render_sequence(info: SequenceInfo, rows: np.ndarray, out_path: str | Path, codec: str = "mp4v") -> Path:
    """Write an annotated video of a sequence."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), info.frame_rate, (info.width, info.height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {out_path}")
    frames = rows[:, 0].astype(int) if len(rows) else np.empty(0, int)
    for f in range(1, info.length + 1):
        frame = cv2.imread(str(info.frame_path(f)))
        cur = rows[frames == f]
        writer.write(draw_tracks(frame, cur, f"{info.name}  frame {f}/{info.length}  tracks {len(cur)}"))
    writer.release()
    return out_path
