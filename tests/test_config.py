from eye_mouse.config import CameraConfig, Config


def test_defaults():
    config = Config()
    assert config.camera.device_index == 0
    assert config.camera.width == 640
    assert 0 < config.smoothing.alpha <= 1


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "config.json"
    original = Config(camera=CameraConfig(device_index=2, width=1280, height=720))

    original.save(path)
    loaded = Config.load(path)

    assert loaded.camera.device_index == 2
    assert loaded.camera.width == 1280
    assert loaded.camera.height == 720


def test_load_missing_file_returns_defaults(tmp_path):
    loaded = Config.load(tmp_path / "does_not_exist.json")
    assert loaded == Config()
