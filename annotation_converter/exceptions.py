"""Exception hierarchy for the annotation_converter package.

All errors raised by readers, writers, and the config loader derive from
:class:`AnnotationConverterError`, so callers that only care about "did the
converter fail" can catch that single base class.
"""


class AnnotationConverterError(Exception):
    """Base class for every error raised by this package."""


class ConfigError(AnnotationConverterError):
    """The configuration file is missing a required field, has an invalid
    value, or names a format that no reader/writer is registered for."""


class FormatError(AnnotationConverterError):
    """A label file could not be parsed as valid data for its declared
    annotation format (malformed JSON/XML/TXT, missing required keys, ...)."""


class MissingImageError(AnnotationConverterError):
    """An annotation refers to an image that has no corresponding entry in
    the source metadata, or an image file has no corresponding label file."""


class OutOfBoundsAnnotationError(AnnotationConverterError):
    """A bounding box lies outside its image's pixel bounds and cannot be
    salvaged by clamping (e.g. it is entirely off-frame or has non-positive
    area after clamping)."""


class UndefinedClassError(AnnotationConverterError):
    """An annotation's source class is not present in the config's
    ``class_mapping``, which is being enforced as an explicit allow-list."""
