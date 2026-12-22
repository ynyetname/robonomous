"""MOTChallenge metadata and result files (frame, id, x, y, w, h, conf, -1, -1, -1)."""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SequenceInfo:
    name: str
    root: Path
    frame_rate: int
    length: int
    width: int
    height: int
    img_dir: str = "img1"
    img_ext: str = ".jpg"

    @property
    def gt_file(self) -> Path:
        return self.root / "gt" / "gt.txt"

    def frame_path(self, frame_id: int) -> Path:
        """Path of a 1-based frame."""
        return self.root / self.img_dir / f"{frame_id:06d}{self.img_ext}"


def read_seqinfo(seq_dir: str | Path) -> SequenceInfo:
    seq_dir = Path(seq_dir)
    ini = seq_dir / "seqinfo.ini"
    if not ini.is_file():
        raise FileNotFoundError(f"{ini} not found - is {seq_dir} a MOTChallenge sequence folder?")
    parser = configparser.ConfigParser()
    parser.read(ini)
    s = parser["Sequence"]
    return SequenceInfo(
        name=s.get("name", seq_dir.name),
        root=seq_dir,
        frame_rate=int(s["frameRate"]),
        length=int(s["seqLength"]),
        width=int(s["imWidth"]),
        height=int(s["imHeight"]),
        img_dir=s.get("imDir", "img1"),
        img_ext=s.get("imExt", ".jpg"),
    )


def tracks_to_rows(frame_id: int, tracks: np.ndarray) -> np.ndarray:
    """Convert BoxMOT output ``[x1, y1, x2, y2, id, conf, cls, det_ind]`` to MOT rows."""
    if tracks is None or len(tracks) == 0:
        return np.empty((0, 7), dtype=np.float64)
    tracks = np.asarray(tracks, dtype=np.float64)
    rows = np.empty((len(tracks), 7), dtype=np.float64)
    rows[:, 0] = frame_id
    rows[:, 1] = tracks[:, 4]
    rows[:, 2] = tracks[:, 0]
    rows[:, 3] = tracks[:, 1]
    rows[:, 4] = tracks[:, 2] - tracks[:, 0]
    rows[:, 5] = tracks[:, 3] - tracks[:, 1]
    rows[:, 6] = tracks[:, 5]
    return rows


def write_mot(path: str | Path, rows: np.ndarray) -> None:
    """Write ``(N, >=6)`` rows in MOTChallenge format, sorted by frame and id."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.asarray(rows, dtype=np.float64)
    if rows.size == 0:
        rows = np.empty((0, 7))
    rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            conf = r[6] if rows.shape[1] > 6 else 1.0
            f.write(
                f"{int(r[0])},{int(r[1])},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f},{r[5]:.2f},{conf:.4f},-1,-1,-1\n"
            )


def read_mot(path: str | Path) -> np.ndarray:
    """Read a MOT file into ``(N, 7)`` rows; 6-column files get conf 1."""
    path = Path(path)
    if path.stat().st_size == 0:
        return np.empty((0, 7), dtype=np.float64)
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    if data.shape[1] < 7:
        data = np.hstack([data[:, :6], np.ones((len(data), 1))])
    return data[:, :7]
