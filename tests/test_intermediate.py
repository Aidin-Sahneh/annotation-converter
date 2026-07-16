"""Tests for the intermediate representation's own validation logic."""

import pytest

from annotation_converter.intermediate import Annotation, ImageRecord, IntermediateDataset, NormalizedBBox


def test_normalized_bbox_accepts_valid_values():
    bbox = NormalizedBBox(cx=0.5, cy=0.5, w=0.2, h=0.3)
    assert (bbox.cx, bbox.cy, bbox.w, bbox.h) == (0.5, 0.5, 0.2, 0.3)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(cx=-0.1, cy=0.5, w=0.2, h=0.3),  # cx below 0
        dict(cx=1.1, cy=0.5, w=0.2, h=0.3),  # cx above 1
        dict(cx=0.5, cy=0.5, w=0.0, h=0.3),  # zero width
        dict(cx=0.5, cy=0.5, w=0.2, h=-0.1),  # negative height
    ],
)
def test_normalized_bbox_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        NormalizedBBox(**kwargs)


def test_bbox_absolute_conversion_round_trips():
    bbox = NormalizedBBox.from_absolute_xywh(x=100, y=50, w=200, h=150, image_width=640, image_height=480)
    assert bbox.cx == pytest.approx(0.3125)
    assert bbox.cy == pytest.approx(125 / 480)

    x, y, w, h = bbox.to_absolute_xywh(640, 480)
    assert (x, y, w, h) == pytest.approx((100, 50, 200, 150))


def test_image_record_rejects_non_positive_dimensions():
    with pytest.raises(ValueError):
        ImageRecord(file_name="a.jpg", width=0, height=10)
    with pytest.raises(ValueError):
        ImageRecord(file_name="a.jpg", width=10, height=-5)


def test_intermediate_dataset_helpers():
    bbox = NormalizedBBox(cx=0.5, cy=0.5, w=0.1, h=0.1)
    image = ImageRecord(
        file_name="a.jpg", width=100, height=100, annotations=[Annotation(class_id=1, bbox=bbox)]
    )
    dataset = IntermediateDataset(class_names=["cat", "dog"], images=[image])

    assert dataset.class_id_for("dog") == 1
    assert dataset.num_annotations == 1
    with pytest.raises(ValueError):
        dataset.class_id_for("bird")
