"""16 Dec 2026: the app uses the camera renaming a model was trained with (train_config.json)."""
import json

from robot.body.runtime import training_rename_map


def test_rename_map_from_train_config(tmp_path):
    rename = {"observation.images.camera1": "observation.images.exterior_1_left",
              "observation.images.camera2": "observation.images.exterior_2_left"}
    (tmp_path / "train_config.json").write_text(json.dumps({"rename_map": rename}), encoding="utf-8")
    assert training_rename_map(str(tmp_path)) == rename


def test_no_rename_map_means_empty(tmp_path):
    assert training_rename_map(str(tmp_path)) == {}                       # no train_config.json
    (tmp_path / "train_config.json").write_text(json.dumps({"rename_map": {}}), encoding="utf-8")
    assert training_rename_map(str(tmp_path)) == {}
    (tmp_path / "train_config.json").write_text("not json", encoding="utf-8")
    assert training_rename_map(str(tmp_path)) == {}
