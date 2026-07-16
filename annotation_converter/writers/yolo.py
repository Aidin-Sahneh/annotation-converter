"""Writer for the YOLO (TXT) annotation format."""

import logging
from pathlib import Path

from ..intermediate import IntermediateDataset
from ..registry import register_writer
from .base import AnnotationWriter

logger = logging.getLogger(__name__)


@register_writer("yolo")
class YOLOWriter(AnnotationWriter):
    """Writes one ``<image-stem>.txt`` label file per image, plus ``classes.txt``
    and an Ultralytics-style ``data.yaml``.

    Each line of a label file is ``class_id cx cy w h``, with every box value
    already normalized to ``[0, 1]`` in the intermediate representation, so
    this writer performs no coordinate math -- only formatting. Images with
    no annotations still get an (empty) label file, matching the convention
    YOLO training pipelines use for background images.
    """

    COORDINATE_PRECISION = 6

    def write(self, dataset: IntermediateDataset) -> None:
        output_dir = self.config.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        for image in dataset.images:
            label_path = output_dir / f"{Path(image.file_name).stem}.txt"
            lines = [self._format_line(ann) for ann in image.annotations]
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        self._write_classes_txt(dataset, output_dir)
        self._write_data_yaml(dataset, output_dir)

        logger.info(
            "Wrote %d label file(s) covering %d annotation(s) to %s",
            len(dataset.images), dataset.num_annotations, output_dir,
        )

    def _format_line(self, ann) -> str:
        p = self.COORDINATE_PRECISION
        return f"{ann.class_id} {ann.bbox.cx:.{p}f} {ann.bbox.cy:.{p}f} {ann.bbox.w:.{p}f} {ann.bbox.h:.{p}f}"

    @staticmethod
    def _write_classes_txt(dataset: IntermediateDataset, output_dir: Path) -> None:
        (output_dir / "classes.txt").write_text(
            "\n".join(dataset.class_names) + ("\n" if dataset.class_names else ""), encoding="utf-8"
        )

    @staticmethod
    def _write_data_yaml(dataset: IntermediateDataset, output_dir: Path) -> None:
        names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(dataset.class_names))
        (output_dir / "data.yaml").write_text(
            "path: .\n"
            "train: images\n"
            "val: images\n"
            f"nc: {len(dataset.class_names)}\n"
            "names:\n"
            f"{names_block}\n",
            encoding="utf-8",
        )
