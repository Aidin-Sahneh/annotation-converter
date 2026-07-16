"""Reader for the YOLO (TXT) annotation format."""

import logging
from pathlib import Path
from typing import List, Optional

from ..exceptions import FormatError, MissingImageError, OutOfBoundsAnnotationError
from ..intermediate import Annotation, ImageRecord, IntermediateDataset, NormalizedBBox
from ..registry import register_reader
from ..utils import get_image_size
from .base import AnnotationReader

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


@register_reader("yolo")
class YOLOReader(AnnotationReader):
    """Reads a directory of YOLO-format ``.txt`` label files.

    ``config.input_labels_path`` must be a directory containing one
    ``<image-stem>.txt`` file per labeled image and a ``classes.txt`` file
    (line *i* names class *i*) -- exactly what
    :class:`~annotation_converter.writers.yolo.YOLOWriter` produces, so its
    output directory is itself a valid input to this reader. YOLO label
    files do not store the image's pixel dimensions, so this reader opens
    each image (via PIL's lazy header read) to recover them.
    """

    def read(self) -> IntermediateDataset:
        labels_dir = self.config.input_labels_path
        images_dir = self.config.images_dir
        source_class_names = self._load_classes_txt(labels_dir)

        image_paths = sorted(
            p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        self.report.images_total = len(image_paths)

        images: List[ImageRecord] = []
        for image_path in image_paths:
            label_path = labels_dir / f"{image_path.stem}.txt"
            if not label_path.exists():
                self._handle_error(
                    MissingImageError(
                        f"image {image_path.name!r} has no corresponding label file "
                        f"{label_path.name!r} in {labels_dir}"
                    ),
                    reason="missing_label_file",
                )
                # Treated the same as an intentionally-empty label file (a background image),
                # not a fatal condition -- the image is still emitted with zero annotations.
                raw_lines: List[str] = []
            else:
                raw_lines = [ln for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

            record = self._build_image_record(image_path, raw_lines, source_class_names)
            if record is not None:
                images.append(record)

        self.report.images_written = len(images)
        self.report.annotations_converted = sum(len(image.annotations) for image in images)
        return IntermediateDataset(class_names=list(self._class_names), images=images)

    # -- internal helpers -------------------------------------------------

    @staticmethod
    def _load_classes_txt(labels_dir: Path) -> List[str]:
        classes_path = labels_dir / "classes.txt"
        if not classes_path.exists():
            raise FormatError(
                f"YOLO label directory {labels_dir} has no classes.txt (line i must name class i)"
            )
        lines = classes_path.read_text(encoding="utf-8").splitlines()
        return [line.strip() for line in lines if line.strip()]

    def _build_image_record(
        self, image_path: Path, raw_lines: List[str], source_class_names: List[str]
    ) -> Optional[ImageRecord]:
        try:
            width, height = get_image_size(image_path)
        except Exception as exc:  # PIL raises several distinct error types for unreadable images
            self._handle_error(
                MissingImageError(f"could not read image {image_path}: {exc}"),
                reason="unreadable_image",
            )
            return None

        record = ImageRecord(file_name=image_path.name, width=width, height=height)
        self.report.annotations_total += len(raw_lines)
        for line_no, line in enumerate(raw_lines, start=1):
            annotation = self._parse_line(line, line_no, image_path.name, source_class_names)
            if annotation is not None:
                record.annotations.append(annotation)
        return record

    def _parse_line(
        self, line: str, line_no: int, file_name: str, source_class_names: List[str]
    ) -> Optional[Annotation]:
        parts = line.split()
        if len(parts) != 5:
            self._handle_error(
                FormatError(f"{file_name}:{line_no}: expected 5 fields, got {len(parts)} ({line!r})"),
                reason="invalid_bbox",
            )
            return None

        try:
            raw_class_id = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError as exc:
            self._handle_error(
                FormatError(f"{file_name}:{line_no}: could not parse fields ({line!r}): {exc}"),
                reason="invalid_bbox",
            )
            return None

        if not 0 <= raw_class_id < len(source_class_names):
            self._handle_error(
                FormatError(
                    f"{file_name}:{line_no}: class id {raw_class_id} has no entry in classes.txt "
                    f"({len(source_class_names)} classes defined)"
                ),
                reason="invalid_category_reference",
            )
            return None
        source_class = source_class_names[raw_class_id]

        target_class = self._resolve_class_name(source_class)
        if target_class is None:
            return None

        try:
            bbox = NormalizedBBox(cx=cx, cy=cy, w=w, h=h)
        except ValueError as exc:
            self._handle_error(
                OutOfBoundsAnnotationError(f"{file_name}:{line_no}: {exc}"), reason="out_of_bounds"
            )
            return None

        return Annotation(class_id=self._class_id_for(target_class), bbox=bbox)
