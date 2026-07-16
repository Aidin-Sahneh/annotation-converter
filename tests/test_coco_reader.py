"""Tests for annotation_converter.readers.coco.COCOReader, one exception path at a time."""

import json
from pathlib import Path

import pytest

from annotation_converter.config import Config
from annotation_converter.exceptions import FormatError, UndefinedClassError
from annotation_converter.readers.coco import COCOReader
from tests.conftest import write_image

CATEGORIES = [{"id": 0, "name": "cat"}, {"id": 1, "name": "dog"}]


def _write_coco(tmp_path: Path, images, annotations, categories=CATEGORIES) -> Path:
    path = tmp_path / "instances.json"
    path.write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories}), encoding="utf-8"
    )
    return path


def _config(tmp_path: Path, labels_path: Path, class_mapping=None, on_error: str = "skip") -> Config:
    return Config(
        images_dir=tmp_path / "images",
        input_labels_path=labels_path,
        input_format="coco",
        output_format="yolo",
        output_dir=tmp_path / "out",
        class_mapping=class_mapping,
        on_error=on_error,
    )


def test_valid_annotation_converts_with_correct_coordinates(tmp_path):
    (tmp_path / "images").mkdir()
    write_image(tmp_path / "images" / "a.jpg", 640, 480)
    images = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    annotations = [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [100, 50, 200, 150]}]
    labels_path = _write_coco(tmp_path, images, annotations)

    reader = COCOReader(_config(tmp_path, labels_path))
    dataset = reader.read()

    assert dataset.num_annotations == 1
    ann = dataset.images[0].annotations[0]
    assert dataset.class_names[ann.class_id] == "cat"
    assert ann.bbox.cx == pytest.approx(0.3125)
    assert ann.bbox.cy == pytest.approx(125 / 480)
    assert ann.bbox.w == pytest.approx(0.3125)
    assert ann.bbox.h == pytest.approx(150 / 480)
    assert reader.report.skipped == []
    assert reader.report.annotations_converted == 1


def test_orphan_annotation_is_skipped(tmp_path):
    (tmp_path / "images").mkdir()
    write_image(tmp_path / "images" / "a.jpg", 640, 480)
    images = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    annotations = [{"id": 1, "image_id": 999, "category_id": 0, "bbox": [0, 0, 10, 10]}]
    labels_path = _write_coco(tmp_path, images, annotations)

    reader = COCOReader(_config(tmp_path, labels_path))
    dataset = reader.read()

    assert dataset.num_annotations == 0
    assert dataset.images[0].file_name == "a.jpg"  # the (unrelated) valid image is still kept
    assert reader.report.count_by_reason() == {"orphan_annotation": 1}


def test_fully_out_of_bounds_annotation_is_dropped(tmp_path):
    (tmp_path / "images").mkdir()
    write_image(tmp_path / "images" / "a.jpg", 640, 480)
    images = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    annotations = [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [1000, 1000, 10, 10]}]
    labels_path = _write_coco(tmp_path, images, annotations)

    reader = COCOReader(_config(tmp_path, labels_path))
    dataset = reader.read()

    assert dataset.num_annotations == 0
    assert reader.report.count_by_reason() == {"out_of_bounds": 1}


def test_partially_out_of_bounds_annotation_is_clamped_and_kept(tmp_path):
    (tmp_path / "images").mkdir()
    write_image(tmp_path / "images" / "a.jpg", 640, 480)
    images = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    annotations = [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [-10, 10, 60, 60]}]
    labels_path = _write_coco(tmp_path, images, annotations)

    reader = COCOReader(_config(tmp_path, labels_path))
    dataset = reader.read()

    assert dataset.num_annotations == 1
    assert reader.report.skipped == []  # clamping is a correction, not a drop
    bbox = dataset.images[0].annotations[0].bbox
    # clamped absolute box is [0, 10, 50, 60] on a 640x480 image
    assert bbox.cx == pytest.approx(25 / 640)
    assert bbox.w == pytest.approx(50 / 640)


def test_undefined_class_is_skipped_by_default(tmp_path):
    (tmp_path / "images").mkdir()
    write_image(tmp_path / "images" / "a.jpg", 640, 480)
    images = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    annotations = [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]}]  # category "dog"
    labels_path = _write_coco(tmp_path, images, annotations)

    reader = COCOReader(_config(tmp_path, labels_path, class_mapping={"cat": "cat"}))  # "dog" omitted
    dataset = reader.read()

    assert dataset.num_annotations == 0
    assert reader.report.count_by_reason() == {"undefined_class": 1}


def test_undefined_class_raises_when_on_error_is_raise(tmp_path):
    (tmp_path / "images").mkdir()
    write_image(tmp_path / "images" / "a.jpg", 640, 480)
    images = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    annotations = [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]}]
    labels_path = _write_coco(tmp_path, images, annotations)

    reader = COCOReader(_config(tmp_path, labels_path, class_mapping={"cat": "cat"}, on_error="raise"))
    with pytest.raises(UndefinedClassError):
        reader.read()


def test_class_mapping_can_merge_and_filter_classes(tmp_path):
    (tmp_path / "images").mkdir()
    write_image(tmp_path / "images" / "a.jpg", 640, 480)
    images = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 10, 10]},  # cat -> animal
        {"id": 2, "image_id": 1, "category_id": 1, "bbox": [20, 20, 10, 10]},  # dog -> filtered out
    ]
    labels_path = _write_coco(tmp_path, images, annotations)

    reader = COCOReader(_config(tmp_path, labels_path, class_mapping={"cat": "animal", "dog": None}))
    dataset = reader.read()

    assert dataset.class_names == ["animal"]
    assert dataset.num_annotations == 1
    assert reader.report.skipped == []  # an intentional null-mapping filter is not an error


def test_image_without_backing_file_is_dropped_with_its_annotations(tmp_path):
    (tmp_path / "images").mkdir()  # a.jpg is deliberately never written
    images = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    annotations = [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [0, 0, 10, 10]}]
    labels_path = _write_coco(tmp_path, images, annotations)

    reader = COCOReader(_config(tmp_path, labels_path))
    dataset = reader.read()

    assert dataset.images == []
    assert reader.report.count_by_reason() == {"missing_image_file": 1}


def test_image_with_zero_annotations_is_kept(tmp_path):
    (tmp_path / "images").mkdir()
    write_image(tmp_path / "images" / "a.jpg", 640, 480)
    images = [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}]
    labels_path = _write_coco(tmp_path, images, annotations=[])

    reader = COCOReader(_config(tmp_path, labels_path))
    dataset = reader.read()

    assert len(dataset.images) == 1
    assert dataset.images[0].annotations == []


def test_malformed_json_raises_format_error(tmp_path):
    (tmp_path / "images").mkdir()
    labels_path = tmp_path / "bad.json"
    labels_path.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(FormatError):
        COCOReader(_config(tmp_path, labels_path)).read()


def test_missing_label_file_raises_format_error(tmp_path):
    (tmp_path / "images").mkdir()
    reader = COCOReader(_config(tmp_path, tmp_path / "does_not_exist.json"))
    with pytest.raises(FormatError):
        reader.read()
