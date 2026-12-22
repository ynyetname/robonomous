import pytest

from robonomous.config import DEFAULT_CONFIG, apply_override, load_config


def test_default_config_loads():
    cfg = load_config()
    assert DEFAULT_CONFIG.is_file()
    assert {"data", "runtime", "detection", "reid", "tracker", "postprocess", "video"} <= set(cfg)


def test_override_parses_yaml_types():
    cfg = load_config(overrides=["detection.imgsz=1280", "tracker.with_reid=false", "detection.classes=[0, 1]"])
    assert cfg["detection"]["imgsz"] == 1280
    assert cfg["tracker"]["with_reid"] is False
    assert cfg["detection"]["classes"] == [0, 1]


@pytest.mark.parametrize("bad", ["tracker.not_a_key=1", "nosection.key=1"])
def test_unknown_keys_fail_loudly(bad):
    with pytest.raises(KeyError):
        apply_override(load_config(), bad)


def test_override_needs_equals():
    with pytest.raises(ValueError):
        apply_override(load_config(), "tracker.match_thresh")
