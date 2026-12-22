"""Post-processing of ``(N, 7)`` MOT rows: frame, id, x, y, w, h, conf."""

from __future__ import annotations

import numpy as np


def clip_to_frame(rows: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip boxes to the image and drop those left with no area."""
    if len(rows) == 0:
        return rows
    rows = rows.copy()
    x1 = np.clip(rows[:, 2], 0, width)
    y1 = np.clip(rows[:, 3], 0, height)
    x2 = np.clip(rows[:, 2] + rows[:, 4], 0, width)
    y2 = np.clip(rows[:, 3] + rows[:, 5], 0, height)
    rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5] = x1, y1, x2 - x1, y2 - y1
    return rows[(rows[:, 4] > 1) & (rows[:, 5] > 1)]


def remove_short_tracks(rows: np.ndarray, min_len: int) -> np.ndarray:
    """Drop tracks seen in fewer than ``min_len`` frames."""
    if min_len <= 1 or len(rows) == 0:
        return rows
    ids, counts = np.unique(rows[:, 1], return_counts=True)
    keep = set(ids[counts >= min_len].tolist())
    return rows[np.isin(rows[:, 1], list(keep))]


def interpolate_gaps(rows: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill gaps of up to ``max_gap`` frames in each track (conf = lower end)."""
    if max_gap <= 0 or len(rows) == 0:
        return rows
    out = [rows]
    order = np.lexsort((rows[:, 0], rows[:, 1]))
    srt = rows[order]
    same_id = srt[1:, 1] == srt[:-1, 1]
    gap = srt[1:, 0] - srt[:-1, 0] - 1
    for i in np.nonzero(same_id & (gap >= 1) & (gap <= max_gap))[0]:
        a, b = srt[i], srt[i + 1]
        n = int(gap[i])
        t = (np.arange(1, n + 1) / (n + 1))[:, None]
        fill = a + (b - a) * t
        fill[:, 0] = a[0] + np.arange(1, n + 1)
        fill[:, 1] = a[1]
        fill[:, 6] = min(a[6], b[6])
        out.append(fill)
    res = np.vstack(out)
    return res[np.lexsort((res[:, 1], res[:, 0]))]


def smooth_tracks(rows: np.ndarray, sigma: float) -> np.ndarray:
    """Smooth each track's boxes over time with a local-linear Gaussian kernel (``sigma`` in frames).

    Local-linear fitting avoids the lag a plain moving average has at track ends.
    """
    if sigma <= 0 or len(rows) == 0:
        return rows
    rows = rows.copy()
    radius = 3 * sigma
    for tid in np.unique(rows[:, 1]):
        idx = np.nonzero(rows[:, 1] == tid)[0]
        if len(idx) < 3:
            continue
        t = rows[idx, 0]
        x = rows[idx, 2:6]
        d = t[None, :] - t[:, None]
        w = np.exp(-0.5 * (d / sigma) ** 2) * (np.abs(d) <= radius)
        s0, s1, s2 = w.sum(1), (w * d).sum(1), (w * d * d).sum(1)
        t0, t1 = w @ x, (w * d) @ x
        den = s0 * s2 - s1 ** 2
        ok = den > 1e-9
        fit = t0 / s0[:, None]
        fit[ok] = (s2[ok, None] * t0[ok] - s1[ok, None] * t1[ok]) / den[ok, None]
        rows[idx, 2:6] = fit
    return rows


def postprocess(rows: np.ndarray, cfg: dict, width: int, height: int) -> np.ndarray:
    """Apply the enabled post-processing steps."""
    if cfg.get("clip_to_frame", True):
        rows = clip_to_frame(rows, width, height)
    rows = remove_short_tracks(rows, int(cfg.get("min_track_len", 0)))
    rows = interpolate_gaps(rows, int(cfg.get("interpolate_max_gap", 0)))
    sigma = float(cfg.get("smooth_sigma", 0))
    if sigma > 0:
        rows = smooth_tracks(rows, sigma)
        if cfg.get("clip_to_frame", True):
            rows = clip_to_frame(rows, width, height)
    return rows
