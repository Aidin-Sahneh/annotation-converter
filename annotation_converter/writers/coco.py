"""Writer for the COCO (JSON) annotation format."""

import json
import logging

from ..intermediate import IntermediateDataset
from ..registry import register_writer
from .base import AnnotationWriter

logger = logging.getLogger(__name__)


@register_writer("coco")
class COCOWriter(AnnotationWriter):
    """Writes an :class:`IntermediateDataset` back out as a single COCO-format JSON file.

    Useful as a target format in its own right, and -- chained after a YOLO
    round trip (COCO -> YOLO -> COCO) -- as a strong correctness check that
    coordinates survive the normalize/denormalize cycle intact.
    """

    OUTPUT_FILENAME = "instances.json"

    def write(self, dataset: IntermediateDataset) -> None:
        output_dir = self.config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        categories = [
            {"id": class_id, "name": name, "supercategory": "none"}
            for class_id, name in enumerate(dataset.class_names)
        ]

        images = []
        annotations = []
        next_annotation_id = 1
        for image_id, image in enumerate(dataset.images, start=1):
            images.append(
                {"id": image_id, "file_name": image.file_name, "width": image.width, "height": image.height}
            )
            for ann in image.annotations:
                x, y, w, h = ann.bbox.to_absolute_xywh(image.width, image.height)
                annotations.append(
                    {
                        "id": next_annotation_id,
                        "image_id": image_id,
                        "category_id": ann.class_id,
                        "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                        "area": round(w * h, 2),
                        "iscrowd": 0,
                    }
                )
                next_annotation_id += 1

        payload = {"images": images, "annotations": annotations, "categories": categories}
        output_path = output_dir / self.OUTPUT_FILENAME
        with output_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        logger.info("Wrote %d images and %d annotations to %s", len(images), len(annotations), output_path)
