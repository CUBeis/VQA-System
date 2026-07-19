import importlib
from pathlib import Path

import pytest


def _fresh_config(monkeypatch, env: dict | None = None):
    """Re-import utils.config with a controlled environment."""
    for key in [
        "VQA_PROJECT_ROOT", "VQA_DATA_DIR", "VQA_COCO_IMAGES_DIR",
        "VQA_VQA_ANNOTATIONS_DIR", "VQA_PROCESSED_DIR", "VQA_CHECKPOINT_DIR",
        "VQA_LOG_DIR",
    ]:
        monkeypatch.delenv(key, raising=False)
    for k, v in (env or {}).items():
        monkeypatch.setenv(k, v)
    import utils.config as cfg
    return importlib.reload(cfg)


def test_project_root_is_repo_root_not_hardcoded(monkeypatch):
    cfg = _fresh_config(monkeypatch)
    root = cfg.get_project_root()
    # Real repo root contains these packages; the old hardcoded 'd:/cnn' must be gone.
    assert (root / "utils").is_dir()
    assert (root / "models").is_dir()
    assert str(root).lower() != "d:/cnn"


def test_project_root_env_override(monkeypatch, tmp_path):
    cfg = _fresh_config(monkeypatch, {"VQA_PROJECT_ROOT": str(tmp_path)})
    assert cfg.get_project_root() == Path(str(tmp_path))


def test_paths_derive_from_root(monkeypatch, tmp_path):
    cfg = _fresh_config(monkeypatch, {"VQA_PROJECT_ROOT": str(tmp_path)})
    paths = cfg.PathConfig()
    assert Path(paths.checkpoint_dir) == tmp_path / "checkpoints"
    assert Path(paths.processed_dir) == tmp_path / "data" / "processed"
    assert Path(paths.best_model_path) == tmp_path / "checkpoints" / "best_model.pth"


def test_import_has_no_dir_side_effects(monkeypatch, tmp_path):
    cfg = _fresh_config(monkeypatch, {"VQA_PROJECT_ROOT": str(tmp_path)})
    paths = cfg.PathConfig()
    # Merely constructing config must NOT create directories.
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "logs").exists()
    # ensure_dirs() is the explicit, opt-in creation step.
    paths.ensure_dirs()
    assert (tmp_path / "checkpoints").is_dir()
    assert (tmp_path / "logs").is_dir()
    assert (tmp_path / "data" / "processed").is_dir()


def test_data_dir_env_override(monkeypatch, tmp_path):
    cfg = _fresh_config(monkeypatch, {"VQA_COCO_IMAGES_DIR": "/kaggle/input/coco/images"})
    paths = cfg.PathConfig()
    assert paths.coco_images_dir == "/kaggle/input/coco/images"


def test_env_bool_parsing(monkeypatch):
    cfg = _fresh_config(monkeypatch)
    monkeypatch.setenv("FLAG", "true");  assert cfg._env_bool("FLAG") is True
    monkeypatch.setenv("FLAG", "0");     assert cfg._env_bool("FLAG") is False
    monkeypatch.delenv("FLAG", raising=False)
    assert cfg._env_bool("FLAG", default=True) is True
