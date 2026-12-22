import numpy as np

from robonomous.postprocess import (clip_to_frame, interpolate_gaps, postprocess, remove_short_tracks,
                                    smooth_tracks)
from robonomous.tune import sample_trials, search_space


def test_smoothing_keeps_linear_motion_and_reduces_jitter():
    f = np.arange(1, 41, dtype=float)
    straight = np.column_stack([f, np.ones_like(f), 10 + 3 * f, 50 + f, 40 + 0 * f, 100 + 0 * f, 0.9 + 0 * f])
    np.testing.assert_allclose(smooth_tracks(straight, 3), straight, atol=1e-6)
    noisy = straight.copy()
    noisy[:, 2] += np.random.default_rng(0).normal(0, 2, len(f))
    err = lambda r: np.abs(r[:, 2] - straight[:, 2]).mean()
    assert err(smooth_tracks(noisy, 3)) < 0.6 * err(noisy)


def test_search_space_filter_and_small_space():
    space = search_space(["postprocess.smooth"])
    assert list(space) == ["postprocess.smooth_sigma"]
    trials = sample_trials(100, 0, space)
    assert len(trials) == 1 + len(space["postprocess.smooth_sigma"])


def test_clip_keeps_partially_visible_boxes():
    rows = np.array([
        [1, 1, -20, 10, 60, 100, 0.9],    # sticks out on the left -> clipped, kept
        [1, 2, 1900, 1000, 50, 100, 0.9],  # sticks out bottom-right -> clipped, kept
        [1, 3, 2000, 10, 50, 50, 0.9],     # fully outside -> dropped
    ])
    out = clip_to_frame(rows, 1920, 1080)
    np.testing.assert_allclose(out[:, 1], [1, 2])
    np.testing.assert_allclose(out[0, 2:6], [0, 10, 40, 100])
    np.testing.assert_allclose(out[1, 2:6], [1900, 1000, 20, 80])


def test_remove_short_tracks():
    rows = np.array([[f, 1, 0, 0, 10, 10, 1] for f in range(1, 11)] + [[1, 2, 0, 0, 10, 10, 1]])
    assert set(remove_short_tracks(rows, 5)[:, 1]) == {1}
    assert len(remove_short_tracks(rows, 0)) == len(rows)


def test_interpolation_fills_short_gaps_only():
    rows = np.array([
        [1, 1, 0, 0, 10, 10, 0.9],
        [5, 1, 40, 0, 10, 10, 0.7],    # 3 missing frames -> filled
        [1, 2, 0, 0, 10, 10, 0.9],
        [20, 2, 0, 0, 10, 10, 0.9],    # 18 missing frames -> > max_gap, left alone
    ])
    out = interpolate_gaps(rows, max_gap=5)
    t1 = out[out[:, 1] == 1]
    np.testing.assert_allclose(t1[:, 0], [1, 2, 3, 4, 5])
    np.testing.assert_allclose(t1[:, 2], [0, 10, 20, 30, 40])
    np.testing.assert_allclose(t1[1:4, 6], 0.7)
    assert len(out[out[:, 1] == 2]) == 2
    assert np.all(np.diff(out[:, 0]) >= 0), "output must stay sorted by frame"


def test_postprocess_disabled_is_identity():
    rows = np.array([[1, 1, 10, 10, 10, 10, 1.0], [3, 1, 30, 10, 10, 10, 1.0]])
    cfg = {"clip_to_frame": False, "min_track_len": 0, "interpolate_max_gap": 0}
    np.testing.assert_array_equal(postprocess(rows, cfg, 100, 100), rows)
