"""Live tracking on a webcam or video file, printing one JSON line of tracks per frame."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2

from robonomous.detector import Detector, resolve_weights
from robonomous.mot import tracks_to_rows
from robonomous.tracker import make_tracker
from robonomous.visualize import draw_tracks


def run_demo(cfg: dict, source: str, output: str | None = None, show: bool = True,
             emit_json: bool = True, max_frames: int | None = None) -> int:
    rt = cfg["runtime"]
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source {source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 0 < fps <= 120 else 30.0  # webcams often report 0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector = Detector(cfg["detection"], rt["device"], rt["half"], rt["weights_dir"])
    tracker = make_tracker(cfg["tracker"], resolve_weights(cfg["reid"]["weights"], rt["weights_dir"]),
                           rt["device"], rt["half"], int(round(fps)))
    writer = None
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*cfg["video"]["codec"]), fps, (width, height))

    n, t0 = 0, time.time()
    try:
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            rows = tracks_to_rows(n, tracker.update(detector(frame), frame))
            if emit_json:
                print(json.dumps({
                    "frame": n, "timestamp": round(time.time(), 3),
                    "tracks": [{"id": int(r[1]), "bbox": [round(float(v), 1) for v in r[2:6]],
                                "conf": round(float(r[6]), 3)} for r in rows],
                }), flush=True)
            draw_tracks(frame, rows, f"{n / (time.time() - t0):.1f} FPS  tracks {len(rows)}")
            if writer is not None:
                writer.write(frame)
            if show:
                cv2.imshow("Robonomous", frame)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):  # Esc or q
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    if n:
        print(f"Average speed: {n / (time.time() - t0):.1f} FPS over {n} frames ({width}x{height})")
    return n
