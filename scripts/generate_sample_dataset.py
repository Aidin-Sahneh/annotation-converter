"""Generate a small, deterministic COCO-format sample dataset for the demo and test suite.

Produces exactly 100 annotations across 25 images (24 backed by a real
placeholder image file on disk, 1 deliberately missing), covering every
exception-handling path the converter is required to support:

  - 2 annotations reference an image_id absent from "images"        -> orphan_annotation
  - 4 annotations sit on an image whose file is never written       -> missing_image_file
  - 2 annotations lie entirely outside their image                  -> out_of_bounds (dropped)
  - 3 annotations partially overflow their image                    -> clamped and kept
  - 8 annotations use category "traffic_light", which the demo
    config's class_mapping deliberately omits                       -> undefined_class
  - 1 image (id=2) has zero annotations                              -> background image
  - 1 "golden" annotation with a hand-computable expected YOLO line, used
    by the demo script's coordinate spot check
  - 80 generic, fully valid annotations spread deterministically across
    the remaining images and classes

Total: 2 + 4 + 2 + 3 + 8 + 1 + 80 = 100 annotations, matching the
assignment's "100 COCO labels" demonstration requirement.

Run directly: ``python scripts/generate_sample_dataset.py``
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

OUTPUT_ROOT = Path(__file__).resolve().parent.parent / "sample_data" / "coco"
IMAGES_DIR = OUTPUT_ROOT / "images"
ANNOTATIONS_PATH = OUTPUT_ROOT / "instances_sample.json"

CATEGORIES = ["person", "car", "bicycle", "dog", "traffic_light"]

IMAGE_SIZES: Dict[int, Tuple[int, int]] = {
    **{i: (640, 480) for i in range(1, 11)},
    **{i: (800, 600) for i in range(11, 21)},
    **{i: (320, 240) for i in range(21, 26)},
}

MISSING_FILE_IMAGE_ID = 1
BACKGROUND_IMAGE_ID = 2
OUT_OF_BOUNDS_IMAGE_ID = 3
CLAMPED_IMAGE_ID = 4
TRAFFIC_LIGHT_IMAGE_IDS = [5, 6, 7, 8]
GENERIC_IMAGE_IDS = list(range(9, 26))  # 17 images

# Hand-verifiable annotation: on a 640x480 image, bbox=[100, 50, 200, 150] (x, y, w, h, absolute)
# -> cx=200/640=0.3125, cy=125/480=0.260417, w=200/640=0.3125, h=150/480=0.3125
GOLDEN_IMAGE_ID = 9
GOLDEN_BBOX = [100.0, 50.0, 200.0, 150.0]
GOLDEN_CATEGORY = "person"


def _image_entry(image_id: int) -> dict:
    w, h = IMAGE_SIZES[image_id]
    return {"id": image_id, "file_name": f"img_{image_id:03d}.jpg", "width": w, "height": h}


def _write_placeholder_image(image_id: int) -> None:
    w, h = IMAGE_SIZES[image_id]
    color = (image_id * 7 % 256, image_id * 31 % 256, image_id * 53 % 256)
    Image.new("RGB", (w, h), color=color).save(IMAGES_DIR / f"img_{image_id:03d}.jpg")


def build_dataset() -> dict:
    """Build the full COCO-format dict described in the module docstring."""
    images = [_image_entry(i) for i in range(1, 26)]
    categories = [{"id": i, "name": name, "supercategory": "none"} for i, name in enumerate(CATEGORIES)]
    category_id = {name: i for i, name in enumerate(CATEGORIES)}

    annotations: List[dict] = []
    next_id = [1]

    def add(image_id: int, category: str, bbox: List[float]) -> None:
        annotations.append(
            {
                "id": next_id[0],
                "image_id": image_id,
                "category_id": category_id[category],
                "bbox": [round(v, 2) for v in bbox],
                "area": round(bbox[2] * bbox[3], 2),
                "iscrowd": 0,
            }
        )
        next_id[0] += 1

    # 1) Orphan annotations: image_ids that do not exist in "images".
    add(999, "person", [10.0, 10.0, 50.0, 50.0])
    add(1000, "person", [10.0, 10.0, 50.0, 50.0])

    # 2) Annotations on the image whose file will never be written to disk.
    for k in range(4):
        add(MISSING_FILE_IMAGE_ID, "car", [20.0 + 30 * k, 20.0, 25.0, 40.0])

    # 3) Fully out-of-bounds annotations (zero overlap with the image) -> dropped.
    w, h = IMAGE_SIZES[OUT_OF_BOUNDS_IMAGE_ID]
    add(OUT_OF_BOUNDS_IMAGE_ID, "dog", [w + 50.0, h + 50.0, 30.0, 30.0])
    add(OUT_OF_BOUNDS_IMAGE_ID, "dog", [-100.0, -100.0, 20.0, 20.0])

    # 4) Partially out-of-bounds annotations -> clamped to the image bounds, then kept.
    w, h = IMAGE_SIZES[CLAMPED_IMAGE_ID]
    for box in (
        [-10.0, 10.0, 60.0, 60.0],       # overflows the left edge
        [w - 20.0, 10.0, 60.0, 60.0],    # overflows the right edge
        [10.0, h - 20.0, 60.0, 60.0],    # overflows the bottom edge
    ):
        add(CLAMPED_IMAGE_ID, "bicycle", box)

    # 5) "traffic_light" annotations -- undefined in the demo config's class_mapping.
    for image_id in TRAFFIC_LIGHT_IMAGE_IDS:
        for k in range(2):
            add(image_id, "traffic_light", [10.0 + 15 * k, 10.0, 12.0, 25.0])

    # 6) The golden, hand-verifiable annotation used by the demo script's spot check.
    add(GOLDEN_IMAGE_ID, GOLDEN_CATEGORY, GOLDEN_BBOX)

    # 7) Remaining generic, fully valid annotations: deterministic grid placement, round-robin
    #    across the 17 "generic" images and the 4 non-traffic-light categories.
    generic_categories = ["person", "car", "bicycle", "dog"]
    remaining = 100 - len(annotations)
    for k in range(remaining):
        image_id = GENERIC_IMAGE_IDS[k % len(GENERIC_IMAGE_IDS)]
        w, h = IMAGE_SIZES[image_id]
        category = generic_categories[k % len(generic_categories)]
        box_w, box_h = w * 0.1, h * 0.1
        col, row = k % 5, (k // 5) % 5
        x = min(w - box_w - 1, 10 + col * (box_w + 5))
        y = min(h - box_h - 1, 10 + row * (box_h + 5))
        add(image_id, category, [x, y, box_w, box_h])

    assert len(annotations) == 100, f"expected exactly 100 annotations, built {len(annotations)}"
    return {"images": images, "annotations": annotations, "categories": categories}


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset()

    with ANNOTATIONS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(dataset, fh, indent=2)

    for image_id in range(1, 26):
        if image_id == MISSING_FILE_IMAGE_ID:
            continue  # deliberately not written, to exercise the missing-image-file path
        _write_placeholder_image(image_id)

    written = len(list(IMAGES_DIR.glob("*.jpg")))
    print(f"Wrote {ANNOTATIONS_PATH.relative_to(OUTPUT_ROOT.parent.parent)} "
          f"({len(dataset['annotations'])} annotations, {len(dataset['images'])} image records)")
    print(f"Wrote {written} placeholder image file(s) to {IMAGES_DIR.relative_to(OUTPUT_ROOT.parent.parent)} "
          f"(image_id={MISSING_FILE_IMAGE_ID} intentionally has no file)")


if __name__ == "__main__":
    main()
