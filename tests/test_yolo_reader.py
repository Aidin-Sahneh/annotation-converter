"""Tests for annotation_converter.readers.yolo.YOLOReader, including a COCO<->YOLO round trip."""

import pytest

from annotation_converter.config import Config
from annotation_converter.exceptions import FormatError
from annotation_converter.intermediate import Annotation, ImageRecord, IntermediateDataset, NormalizedBBox
from annotation_converter.readers.yolo import YOLOReader
from annotation_converter.writers.yolo import YOLOWriter
from tests.conftest import write_image


def _config(tmp_path, images_dir, labels_dir, class_mapping=None, on_error="skip"):
    return Config(
        images_dir=images_dir,
        input_labels_path=labels_dir,
        input_format="yolo",
        output_format="coco",
        output_dir=tmp_path / "out",
        class_mapping=class_mapping,
        on_error=on_error,
    )


def test_round_trip_through_yolo_writer_preserves_coordinates(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    write_image(images_dir / "a.jpg", 640, 480)

    bbox = NormalizedBBox.from_absolute_xywh(100, 50, 200, 150, 640, 480)
    dataset = IntermediateDataset(
        class_names=["person"],
        images=[
            ImageRecord(
                file_name="a.jpg", width=640, height=480, annotations=[Annotation(class_id=0, bbox=bbox)]
            )
        ],
    )

    labels_dir = tmp_path / "labels"
    write_config = Config(
        images_dir=images_dir, input_labels_path=tmp_path / "unused", input_format="coco",
        output_format="yolo", output_dir=labels_dir,
    )
    YOLOWriter(write_config).write(dataset)

    reader = YOLOReader(_config(tmp_path, images_dir, labels_dir))
    round_tripped = reader.read()

    assert round_tripped.num_annotations == 1
    out_bbox = round_tripped.images[0].annotations[0].bbox
    assert out_bbox.cx == pytest.approx(bbox.cx, abs=1e-6)
    assert out_bbox.cy == pytest.approx(bbox.cy, abs=1e-6)
    assert out_bbox.w == pytest.approx(bbox.w, abs=1e-6)
    assert out_bbox.h == pytest.approx(bbox.h, abs=1e-6)
    assert reader.report.skipped == []


def test_missing_label_file_is_not_fatal(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    write_image(images_dir / "a.jpg", 100, 100)

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "classes.txt").write_text("cat\n", encoding="utf-8")
    # no a.txt written -> "a.jpg" has no corresponding label file

    reader = YOLOReader(_config(tmp_path, images_dir, labels_dir))
    dataset = reader.read()

    assert len(dataset.images) == 1
    assert dataset.images[0].annotations == []
    assert reader.report.count_by_reason() == {"missing_label_file": 1}


def test_missing_classes_txt_raises_format_error(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()

    with pytest.raises(FormatError):
        YOLOReader(_config(tmp_path, images_dir, labels_dir)).read()


def test_out_of_range_line_is_skipped(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    write_image(images_dir / "a.jpg", 100, 100)

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "classes.txt").write_text("cat\n", encoding="utf-8")
    (labels_dir / "a.txt").write_text("0 1.5 0.5 0.1 0.1\n", encoding="utf-8")  # cx out of [0, 1]

    reader = YOLOReader(_config(tmp_path, images_dir, labels_dir))
    dataset = reader.read()

    assert dataset.num_annotations == 0
    assert reader.report.count_by_reason() == {"out_of_bounds": 1}


def test_malformed_line_is_skipped(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    write_image(images_dir / "a.jpg", 100, 100)

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "classes.txt").write_text("cat\n", encoding="utf-8")
    (labels_dir / "a.txt").write_text("0 0.5 0.5\n", encoding="utf-8")  # only 3 fields, expected 5

    reader = YOLOReader(_config(tmp_path, images_dir, labels_dir))
    dataset = reader.read()

    assert dataset.num_annotations == 0
    assert reader.report.count_by_reason() == {"invalid_bbox": 1}


def test_undefined_class_id_is_skipped(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    write_image(images_dir / "a.jpg", 100, 100)

    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "classes.txt").write_text("cat\n", encoding="utf-8")  # only class id 0 is defined
    (labels_dir / "a.txt").write_text("5 0.5 0.5 0.1 0.1\n", encoding="utf-8")  # id 5 undefined

    reader = YOLOReader(_config(tmp_path, images_dir, labels_dir))
    dataset = reader.read()

    assert dataset.num_annotations == 0
    assert reader.report.count_by_reason() == {"invalid_category_reference": 1}
