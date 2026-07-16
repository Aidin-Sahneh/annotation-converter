"""Tests for annotation_converter.writers.coco.COCOWriter, including a full
COCO -> YOLO -> COCO round trip through both readers and both writers."""

import json

import pytest

from annotation_converter.config import Config
from annotation_converter.intermediate import Annotation, ImageRecord, IntermediateDataset, NormalizedBBox
from annotation_converter.readers.coco import COCOReader
from annotation_converter.readers.yolo import YOLOReader
from annotation_converter.writers.coco import COCOWriter
from annotation_converter.writers.yolo import YOLOWriter
from tests.conftest import write_image


def _config(tmp_path, **overrides):
    defaults = dict(
        images_dir=tmp_path / "images",
        input_labels_path=tmp_path / "in",
        input_format="coco",
        output_format="coco",
        output_dir=tmp_path / "out",
    )
    defaults.update(overrides)
    return Config(**defaults)


def test_writes_valid_coco_json(tmp_path):
    bbox = NormalizedBBox.from_absolute_xywh(100, 50, 200, 150, 640, 480)
    dataset = IntermediateDataset(
        class_names=["person"],
        images=[
            ImageRecord(
                file_name="a.jpg", width=640, height=480, annotations=[Annotation(class_id=0, bbox=bbox)]
            )
        ],
    )
    config = _config(tmp_path)
    COCOWriter(config).write(dataset)

    payload = json.loads((config.output_dir / "instances.json").read_text(encoding="utf-8"))
    assert payload["categories"] == [{"id": 0, "name": "person", "supercategory": "none"}]
    assert payload["images"][0]["file_name"] == "a.jpg"
    ann = payload["annotations"][0]
    assert ann["bbox"] == pytest.approx([100.0, 50.0, 200.0, 150.0])


def test_full_coco_to_yolo_to_coco_round_trip_preserves_coordinates(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    write_image(images_dir / "a.jpg", 640, 480)

    original_json = tmp_path / "instances.json"
    original_json.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "a.jpg", "width": 640, "height": 480}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [100, 50, 200, 150]}],
                "categories": [{"id": 0, "name": "person"}],
            }
        ),
        encoding="utf-8",
    )

    yolo_dir = tmp_path / "yolo"
    coco_config = _config(
        tmp_path, input_labels_path=original_json, output_format="yolo", output_dir=yolo_dir
    )
    dataset_1 = COCOReader(coco_config).read()
    YOLOWriter(coco_config).write(dataset_1)

    round_trip_json_dir = tmp_path / "coco_again"
    yolo_config = _config(
        tmp_path,
        input_format="yolo",
        input_labels_path=yolo_dir,
        output_format="coco",
        output_dir=round_trip_json_dir,
    )
    dataset_2 = YOLOReader(yolo_config).read()
    COCOWriter(yolo_config).write(dataset_2)

    payload = json.loads((round_trip_json_dir / "instances.json").read_text(encoding="utf-8"))
    bbox = payload["annotations"][0]["bbox"]
    assert bbox == pytest.approx([100.0, 50.0, 200.0, 150.0], abs=0.1)
