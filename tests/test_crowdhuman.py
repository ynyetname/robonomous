import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

_spec = importlib.util.spec_from_file_location(
    "make_crowdhuman_dataset", Path(__file__).parents[1] / "scripts" / "make_crowdhuman_dataset.py")
mcd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mcd)


def _setup(tmp_path):
    (tmp_path / "Images").mkdir()
    Image.new("RGB", (200, 100)).save(tmp_path / "Images" / "a.jpg")
    boxes = [
        {"tag": "person", "fbox": [-20, 10, 60, 100], "extra": {"ignore": 0}},  # clipped at left/bottom
        {"tag": "person", "fbox": [100, 10, 20, 40], "extra": {"ignore": 1}},   # ignored
        {"tag": "mask", "fbox": [150, 10, 40, 40], "extra": {"ignore": 1}},     # crowd region
    ]
    (tmp_path / "ann.odgt").write_text(json.dumps({"ID": "a", "gtboxes": boxes}) + "\n")


def test_convert_keeps_only_clipped_people(tmp_path):
    _setup(tmp_path)
    n_img, n_box = mcd.convert(tmp_path / "ann.odgt", tmp_path / "Images", tmp_path / "out", max_side=1280)
    assert (n_img, n_box) == (1, 1)
    label = np.loadtxt(tmp_path / "out" / "labels" / "a.txt")
    np.testing.assert_allclose(label, [0, 20 / 200, 55 / 100, 40 / 200, 90 / 100], atol=1e-6)


def test_large_images_are_downscaled(tmp_path):
    _setup(tmp_path)
    mcd.convert(tmp_path / "ann.odgt", tmp_path / "Images", tmp_path / "out", max_side=100)
    with Image.open(tmp_path / "out" / "images" / "a.jpg") as im:
        assert im.size == (100, 50)
