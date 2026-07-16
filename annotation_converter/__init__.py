"""Config-driven, OOP annotation-format converter.

Importing this package registers the built-in COCO and YOLO readers/writers
against :mod:`annotation_converter.registry`. Adding support for a new
format is purely additive: write a new ``AnnotationReader``/``AnnotationWriter``
subclass, decorate it with ``@register_reader("name")`` /
``@register_writer("name")``, and import that module for its registration
side effect (as this file does for COCO and YOLO below) -- no existing code
has to change.
"""

from .config import Config
from .converter import Converter
from .exceptions import (
    AnnotationConverterError,
    ConfigError,
    FormatError,
    MissingImageError,
    OutOfBoundsAnnotationError,
    UndefinedClassError,
)
from .intermediate import Annotation, ImageRecord, IntermediateDataset, NormalizedBBox
from .report import ConversionReport, SkipRecord

# Imported for their @register_reader / @register_writer side effects only.
from .readers import coco as _coco_reader  # noqa: F401
from .readers import yolo as _yolo_reader  # noqa: F401
from .writers import coco as _coco_writer  # noqa: F401
from .writers import yolo as _yolo_writer  # noqa: F401

__version__ = "1.0.0"

__all__ = [
    "Config",
    "Converter",
    "AnnotationConverterError",
    "ConfigError",
    "FormatError",
    "MissingImageError",
    "OutOfBoundsAnnotationError",
    "UndefinedClassError",
    "Annotation",
    "ImageRecord",
    "IntermediateDataset",
    "NormalizedBBox",
    "ConversionReport",
    "SkipRecord",
]
