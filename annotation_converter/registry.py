"""Format-name -> reader/writer class registry.

This is what makes the pipeline config-driven instead of hardcoded: a
concrete reader or writer registers itself under a short string (``"coco"``,
``"yolo"``, ...) with a decorator, and :class:`~annotation_converter.converter.Converter`
looks that string up at run time from the config file. Adding support for a
new format is purely additive -- write one new class, decorate it, done; no
existing code has to change.
"""

from typing import TYPE_CHECKING, Dict, Type

from .exceptions import ConfigError

if TYPE_CHECKING:  # pragma: no cover - avoids a runtime import cycle
    from .readers.base import AnnotationReader
    from .writers.base import AnnotationWriter

_READERS: Dict[str, Type["AnnotationReader"]] = {}
_WRITERS: Dict[str, Type["AnnotationWriter"]] = {}


def register_reader(name: str):
    """Class decorator that registers an :class:`AnnotationReader` under ``name`` (case-insensitive)."""

    def decorator(reader_cls: Type["AnnotationReader"]) -> Type["AnnotationReader"]:
        _READERS[name.lower()] = reader_cls
        return reader_cls

    return decorator


def register_writer(name: str):
    """Class decorator that registers an :class:`AnnotationWriter` under ``name`` (case-insensitive)."""

    def decorator(writer_cls: Type["AnnotationWriter"]) -> Type["AnnotationWriter"]:
        _WRITERS[name.lower()] = writer_cls
        return writer_cls

    return decorator


def get_reader_class(name: str) -> Type["AnnotationReader"]:
    """Look up a registered reader class by format name, raising :class:`ConfigError` if unknown."""
    try:
        return _READERS[name.lower()]
    except KeyError as exc:
        raise ConfigError(
            f"Unknown input_format {name!r}. Registered readers: {sorted(_READERS) or 'none'}"
        ) from exc


def get_writer_class(name: str) -> Type["AnnotationWriter"]:
    """Look up a registered writer class by format name, raising :class:`ConfigError` if unknown."""
    try:
        return _WRITERS[name.lower()]
    except KeyError as exc:
        raise ConfigError(
            f"Unknown output_format {name!r}. Registered writers: {sorted(_WRITERS) or 'none'}"
        ) from exc
