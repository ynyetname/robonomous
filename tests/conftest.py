from pathlib import Path

import numpy as np
import pytest


def _gt_rows(n_frames=20, n_people=3):
    """People walking right; columns: frame, id, x, y, w, h, consider, class, vis."""
    rows = []
    for f in range(1, n_frames + 1):
        for pid in range(1, n_people + 1):
            rows.append([f, pid, 50 + 200 * pid + 4 * f, 100 + 10 * pid, 60, 150, 1, 1, 1.0])
    return np.array(rows, dtype=float)


@pytest.fixture
def mot_sequence(tmp_path: Path):
    """Tiny MOTChallenge sequence with seqinfo.ini and gt.txt."""
    n_frames = 20
    seq = tmp_path / "gt" / "TOY-01"
    (seq / "gt").mkdir(parents=True)
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\nname=TOY-01\nimDir=img1\nframeRate=30\n"
        f"seqLength={n_frames}\nimWidth=1280\nimHeight=720\nimExt=.jpg\n"
    )
    gt = _gt_rows(n_frames)
    np.savetxt(seq / "gt" / "gt.txt", gt, fmt="%d,%d,%.1f,%.1f,%.1f,%.1f,%d,%d,%.2f")
    return {"root": tmp_path / "gt", "seq": "TOY-01", "gt": gt, "n_frames": n_frames}
