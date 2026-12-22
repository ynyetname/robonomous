import numpy as np

from robonomous.mot import read_mot, read_seqinfo, tracks_to_rows, write_mot


def test_seqinfo(mot_sequence):
    info = read_seqinfo(mot_sequence["root"] / mot_sequence["seq"])
    assert (info.name, info.length, info.width, info.height, info.frame_rate) == ("TOY-01", 20, 1280, 720, 30)
    assert info.frame_path(7).name == "000007.jpg"


def test_tracks_to_rows_converts_xyxy_to_xywh():
    tracks = np.array([[10, 20, 70, 220, 5, 0.9, 0, 0]])
    rows = tracks_to_rows(3, tracks)
    np.testing.assert_allclose(rows, [[3, 5, 10, 20, 60, 200, 0.9]])
    assert tracks_to_rows(1, np.empty((0, 8))).shape == (0, 7)


def test_write_read_roundtrip_sorted(tmp_path):
    rows = np.array([[2, 1, 1.5, 2.5, 10, 20, 0.5], [1, 2, 0, 0, 5, 5, 0.9], [1, 1, 3, 3, 5, 5, 0.8]])
    p = tmp_path / "res.txt"
    write_mot(p, rows)
    lines = p.read_text().splitlines()
    assert lines[0].startswith("1,1,") and lines[0].endswith(",-1,-1,-1")
    back = read_mot(p)
    np.testing.assert_allclose(back, rows[[2, 1, 0]], atol=1e-4)


def test_legacy_six_column_file(tmp_path):
    p = tmp_path / "old.txt"
    p.write_text("1,1,10,20,30,40\n")
    np.testing.assert_allclose(read_mot(p), [[1, 1, 10, 20, 30, 40, 1]])


def test_empty_file(tmp_path):
    p = tmp_path / "empty.txt"
    write_mot(p, np.empty((0, 7)))
    assert read_mot(p).shape == (0, 7)
