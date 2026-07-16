"""Tests for annotation_converter.writers.yolo.YOLOWriter."""

from annotation_converter.config import Config
from annotation_converter.intermediate import Annotation, ImageRecord, IntermediateDataset, NormalizedBBox
from annotation_converter.writers.yolo import YOLOWriter


def _config(tmp_path):
    return Config(
        images_dir=tmp_path / "images",
        input_labels_path=tmp_path / "in",
        input_format="coco",
        output_format="yolo",
        output_dir=tmp_path / "out",
    )


def test_writes_one_txt_per_image_with_correct_format_and_precision(tmp_path):
    bbox = NormalizedBBox(cx=0.5, cy=0.25, w=0.1, h=0.2)
    images = [
        ImageRecord(
            file_name="a.jpg", width=100, height=100, annotations=[Annotation(class_id=0, bbox=bbox)]
        ),
        ImageRecord(file_name="b.png", width=200, height=200, annotations=[]),  # background image
    ]
    dataset = IntermediateDataset(class_names=["cat", "dog"], images=images)

    config = _config(tmp_path)
    YOLOWriter(config).write(dataset)

    a_txt = (config.output_dir / "a.txt").read_text(encoding="utf-8")
    assert a_txt == "0 0.500000 0.250000 0.100000 0.200000\n"
    assert (config.output_dir / "b.txt").read_text(encoding="utf-8") == ""


def test_writes_classes_txt_and_data_yaml(tmp_path):
    dataset = IntermediateDataset(class_names=["cat", "dog"], images=[])
    config = _config(tmp_path)
    YOLOWriter(config).write(dataset)

    classes = (config.output_dir / "classes.txt").read_text(encoding="utf-8").splitlines()
    assert classes == ["cat", "dog"]

    data_yaml = (config.output_dir / "data.yaml").read_text(encoding="utf-8")
    assert "nc: 2" in data_yaml
    assert "0: cat" in data_yaml
    assert "1: dog" in data_yaml


def test_multiple_annotations_produce_multiple_lines_in_order(tmp_path):
    bbox1 = NormalizedBBox(cx=0.1, cy=0.1, w=0.1, h=0.1)
    bbox2 = NormalizedBBox(cx=0.9, cy=0.9, w=0.05, h=0.05)
    image = ImageRecord(
        file_name="a.jpg",
        width=100,
        height=100,
        annotations=[Annotation(class_id=0, bbox=bbox1), Annotation(class_id=1, bbox=bbox2)],
    )
    dataset = IntermediateDataset(class_names=["cat", "dog"], images=[image])
    config = _config(tmp_path)
    YOLOWriter(config).write(dataset)

    lines = (config.output_dir / "a.txt").read_text(encoding="utf-8").splitlines()
    assert lines == ["0 0.100000 0.100000 0.100000 0.100000", "1 0.900000 0.900000 0.050000 0.050000"]
