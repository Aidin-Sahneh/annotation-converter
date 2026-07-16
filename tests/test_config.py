"""Tests for annotation_converter.config.Config loading and validation."""

import pytest

from annotation_converter.config import Config
from annotation_converter.exceptions import ConfigError


def _base_raw():
    return {
        "images_dir": "images",
        "input_labels_path": "labels.json",
        "input_format": "coco",
        "output_format": "yolo",
        "output_dir": "out",
    }


def test_from_dict_resolves_relative_paths_against_base_dir(tmp_path):
    config = Config.from_dict(_base_raw(), base_dir=tmp_path)
    assert config.images_dir == (tmp_path / "images").resolve()
    assert config.input_labels_path == (tmp_path / "labels.json").resolve()
    assert config.input_format == "coco"
    assert config.output_format == "yolo"
    assert config.on_error == "skip"
    assert config.class_mapping is None


@pytest.mark.parametrize(
    "missing_field", ["images_dir", "input_labels_path", "input_format", "output_format", "output_dir"]
)
def test_from_dict_requires_every_field(tmp_path, missing_field):
    raw = _base_raw()
    del raw[missing_field]
    with pytest.raises(ConfigError):
        Config.from_dict(raw, base_dir=tmp_path)


def test_from_dict_rejects_invalid_on_error(tmp_path):
    raw = _base_raw()
    raw["on_error"] = "ignore"
    with pytest.raises(ConfigError):
        Config.from_dict(raw, base_dir=tmp_path)


def test_from_dict_rejects_non_mapping_class_mapping(tmp_path):
    raw = _base_raw()
    raw["class_mapping"] = ["not", "a", "dict"]
    with pytest.raises(ConfigError):
        Config.from_dict(raw, base_dir=tmp_path)


def test_from_dict_accepts_class_mapping_with_null_target(tmp_path):
    raw = _base_raw()
    raw["class_mapping"] = {"cat": "animal", "dog": None}
    config = Config.from_dict(raw, base_dir=tmp_path)
    assert config.class_mapping == {"cat": "animal", "dog": None}


def test_from_yaml_round_trips_a_real_file(tmp_path):
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(
        "images_dir: images\n"
        "input_labels_path: labels.json\n"
        "input_format: coco\n"
        "output_format: yolo\n"
        "output_dir: out\n"
        "class_mapping:\n"
        "  cat: animal\n"
        "  dog: null\n",
        encoding="utf-8",
    )
    config = Config.from_yaml(yaml_path)
    assert config.class_mapping == {"cat": "animal", "dog": None}
    assert config.images_dir == (tmp_path / "images").resolve()


def test_from_yaml_missing_file_raises_config_error(tmp_path):
    with pytest.raises(ConfigError):
        Config.from_yaml(tmp_path / "does_not_exist.yaml")


def test_from_yaml_rejects_non_mapping_top_level(tmp_path):
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        Config.from_yaml(yaml_path)
