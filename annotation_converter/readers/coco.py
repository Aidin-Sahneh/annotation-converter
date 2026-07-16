"""Reader for the COCO (JSON) annotation format."""

import json
import logging
from typing import Dict, Tuple

from ..exceptions import FormatError, MissingImageError, OutOfBoundsAnnotationError
from ..intermediate import Annotation, ImageRecord, IntermediateDataset, NormalizedBBox
from ..registry import register_reader
from .base import AnnotationReader

logger = logging.getLogger(__name__)


@register_reader("coco")
class COCOReader(AnnotationReader):
    """Reads a single COCO-format JSON file (``images`` / ``annotations`` / ``categories``).

    COCO stores boxes as absolute-pixel ``[x, y, w, h]`` (top-left corner +
    size). This reader clamps any box that partially overflows its image,
    drops (with a logged warning) any box that lies entirely outside it, and
    converts everything that survives into the package's normalized
    center-size :class:`~annotation_converter.intermediate.NormalizedBBox`.
    """

    def read(self) -> IntermediateDataset:
        raw = self._load_json()
        try:
            images_by_id = {img["id"]: img for img in raw.get("images", [])}
            categories_by_id = {cat["id"]: cat["name"] for cat in raw.get("categories", [])}
            image_records: Dict[int, ImageRecord] = {
                image_id: ImageRecord(file_name=meta["file_name"], width=meta["width"], height=meta["height"])
                for image_id, meta in images_by_id.items()
            }
        except KeyError as exc:
            raise FormatError(
                f"COCO file {self.config.input_labels_path} has a record missing key {exc}"
            ) from exc

        self.report.images_total = len(image_records)

        annotations = raw.get("annotations", [])
        self.report.annotations_total = len(annotations)
        for ann in annotations:
            self._convert_annotation(ann, images_by_id, categories_by_id, image_records)

        image_records = self._drop_images_without_files(image_records)

        self.report.images_written = len(image_records)
        self.report.annotations_converted = sum(len(record.annotations) for record in image_records.values())

        return IntermediateDataset(class_names=list(self._class_names), images=list(image_records.values()))

    # -- internal helpers -------------------------------------------------

    def _load_json(self) -> dict:
        path = self.config.input_labels_path
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except FileNotFoundError as exc:
            raise FormatError(f"COCO label file not found: {path}") from exc
        except json.JSONDecodeError as exc:
            raise FormatError(f"COCO label file {path} is not valid JSON: {exc}") from exc

    def _convert_annotation(
        self,
        ann: dict,
        images_by_id: Dict[int, dict],
        categories_by_id: Dict[int, str],
        image_records: Dict[int, ImageRecord],
    ) -> None:
        image_id = ann.get("image_id")
        image_meta = images_by_id.get(image_id)
        if image_meta is None:
            self._handle_error(
                MissingImageError(
                    f"annotation {ann.get('id')} references image_id={image_id!r}, "
                    'which has no entry in this file\'s "images" list'
                ),
                reason="orphan_annotation",
            )
            return

        source_class = categories_by_id.get(ann.get("category_id"))
        if source_class is None:
            self._handle_error(
                FormatError(
                    f"annotation {ann.get('id')} references category_id={ann.get('category_id')!r}, "
                    'which has no entry in this file\'s "categories" list'
                ),
                reason="invalid_category_reference",
            )
            return

        target_class = self._resolve_class_name(source_class)
        if target_class is None:
            return  # filtered by class_mapping, or undefined-and-skipped (already recorded in the report)

        img_w, img_h = image_meta["width"], image_meta["height"]
        try:
            x, y, w, h = self._clamp_bbox(ann.get("bbox"), img_w, img_h, ann.get("id"))
            bbox = NormalizedBBox.from_absolute_xywh(x, y, w, h, img_w, img_h)
        except OutOfBoundsAnnotationError as exc:
            self._handle_error(exc, reason="out_of_bounds")
            return
        except (FormatError, ValueError) as exc:
            self._handle_error(FormatError(str(exc)), reason="invalid_bbox")
            return

        class_id = self._class_id_for(target_class)
        image_records[image_id].annotations.append(Annotation(class_id=class_id, bbox=bbox))

    @staticmethod
    def _clamp_bbox(bbox, img_w: int, img_h: int, ann_id) -> Tuple[float, float, float, float]:
        """Clamp an absolute ``[x, y, w, h]`` box to ``[0, img_w] x [0, img_h]``.

        Raises :class:`OutOfBoundsAnnotationError` if the box has no overlap
        with the image at all (clamping would leave zero or negative area).
        """
        try:
            x, y, w, h = bbox
        except (TypeError, ValueError) as exc:
            raise FormatError(
                f"annotation {ann_id} has a malformed bbox {bbox!r} (expected [x, y, w, h])"
            ) from exc

        x0, y0, x1, y1 = float(x), float(y), float(x) + float(w), float(y) + float(h)
        clamped_x0, clamped_y0 = max(0.0, min(x0, img_w)), max(0.0, min(y0, img_h))
        clamped_x1, clamped_y1 = max(0.0, min(x1, img_w)), max(0.0, min(y1, img_h))
        clamped_w, clamped_h = clamped_x1 - clamped_x0, clamped_y1 - clamped_y0

        if clamped_w <= 0.0 or clamped_h <= 0.0:
            raise OutOfBoundsAnnotationError(
                f"annotation {ann_id} bbox={list(bbox)!r} lies entirely outside its "
                f"{img_w}x{img_h} image and cannot be clamped"
            )
        if (clamped_x0, clamped_y0, clamped_w, clamped_h) != (x0, y0, w, h):
            logger.warning(
                "annotation %s bbox=%s was clamped to fit its %dx%d image -> [%.2f, %.2f, %.2f, %.2f]",
                ann_id, list(bbox), img_w, img_h, clamped_x0, clamped_y0, clamped_w, clamped_h,
            )
        return clamped_x0, clamped_y0, clamped_w, clamped_h

    def _drop_images_without_files(self, image_records: Dict[int, ImageRecord]) -> Dict[int, ImageRecord]:
        """Drop (and report) any image whose file is missing from ``config.images_dir``.

        This is the COCO-side analogue of the "image without a corresponding
        label file" case: here the label data exists (in the JSON) but its
        backing image file does not, so the annotation cannot be trusted or
        visually verified and is dropped along with it.
        """
        kept: Dict[int, ImageRecord] = {}
        for image_id, record in image_records.items():
            if (self.config.images_dir / record.file_name).exists():
                kept[image_id] = record
                continue
            dropped_annotations = len(record.annotations)
            self._handle_error(
                MissingImageError(
                    f"image file {record.file_name!r} (image_id={image_id}) was not found under "
                    f"{self.config.images_dir}; {dropped_annotations} annotation(s) on it are dropped with it"
                ),
                reason="missing_image_file",
            )
        return kept
