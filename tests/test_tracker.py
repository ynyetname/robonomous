import numpy as np

from robonomous.tracker import CachedCMC, make_tracker


def test_tracker_keeps_stable_ids_without_reid():
    cfg = {
        "track_high_thresh": 0.5, "track_low_thresh": 0.1, "new_track_thresh": 0.6, "track_buffer": 30,
        "match_thresh": 0.8, "proximity_thresh": 0.5, "appearance_thresh": 0.25, "cmc_method": "ecc",
        "fuse_first_associate": False, "with_reid": False,
    }
    n = 15
    tracker = make_tracker(cfg, "unused.pt", device="cpu", half=False, frame_rate=30)
    tracker.cmc = CachedCMC(np.tile(np.eye(2, 3, dtype=np.float32), (n, 1, 1)))
    canvas = np.zeros((720, 1280, 3), np.uint8)
    ids_per_person = {0: set(), 1: set()}
    for f in range(n):
        dets = np.array([
            [100 + 5 * f, 100, 160 + 5 * f, 250, 0.9, 0],
            [600 - 5 * f, 300, 660 - 5 * f, 450, 0.9, 0],
        ], dtype=np.float32)
        out = tracker.update(dets, canvas)
        for t in out:
            ids_per_person[int(t[7])].add(int(t[4]))   # column 7 = detection index
    assert all(len(v) == 1 for v in ids_per_person.values())
    assert ids_per_person[0] != ids_per_person[1]


def test_empty_frames_are_accepted():
    cfg = {"track_high_thresh": 0.5, "track_low_thresh": 0.1, "new_track_thresh": 0.6, "track_buffer": 30,
           "match_thresh": 0.8, "proximity_thresh": 0.5, "appearance_thresh": 0.25, "cmc_method": "ecc",
           "fuse_first_associate": False, "with_reid": False}
    tracker = make_tracker(cfg, "unused.pt", device="cpu", half=False)
    tracker.cmc = CachedCMC(np.tile(np.eye(2, 3, dtype=np.float32), (3, 1, 1)))
    out = tracker.update(np.empty((0, 6), np.float32), np.zeros((10, 10, 3), np.uint8))
    assert len(out) == 0
