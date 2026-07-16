"""Loading and validating the pipeline's YAML configuration file.

Every setting the converter needs -- input/output formats, file paths, and
the optional class mapping -- is read from this file. Nothing about a
specific dataset or format pair is hardcoded in the pipeline code itself.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from .exceptions import ConfigError

_REQUIRED_FIELDS = ("images_dir", "input_labels_path", "input_format", "output_format", "output_dir")
_VALID_ON_ERROR = ("skip", "raise")

# class_mapping is source_class_name -> target_class_name, or -> None to drop that class entirely.
ClassMapping = Dict[str, Optional[str]]


@dataclass(frozen=True)
class Config:
    """Fully validated settings for one conversion run.

    Attributes:
        images_dir: Directory containing the dataset's image files.
        input_labels_path: Path to the input label file (a single JSON for
            COCO) or directory (a folder of TXT files for YOLO).
        input_format: Registered name of the reader to use (e.g. ``"coco"``).
        output_format: Registered name of the writer to use (e.g. ``"yolo"``).
        output_dir: Directory the writer should create/populate.
        class_mapping: Optional ``{source_name: target_name_or_None}`` table.
            When set, it is the authoritative list of valid source classes:
            any class encountered that is *not* a key here is treated as
            undefined (see :class:`~annotation_converter.exceptions.UndefinedClassError`).
            A target of ``None`` filters that class out entirely. Multiple
            source names may map to the same target to merge classes. When
            ``class_mapping`` is ``None`` (omitted from the YAML), every
            source class is passed through unchanged.
        on_error: ``"skip"`` (default) logs a warning and drops the offending
            annotation/image, recording it in the run's
            :class:`~annotation_converter.report.ConversionReport`.
            ``"raise"`` propagates the first such error instead.
    """

    images_dir: Path
    input_labels_path: Path
    input_format: str
    output_format: str
    output_dir: Path
    class_mapping: Optional[ClassMapping] = None
    on_error: str = "skip"

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load and validate a :class:`Config` from a YAML file.

        Relative paths inside the YAML (``images_dir``, ``input_labels_path``,
        ``output_dir``) are resolved relative to the YAML file's own
        directory, not the process's current working directory, so a config
        file remains valid no matter where it is invoked from.
        """
        path = Path(path)
        try:
            with path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh)
        except FileNotFoundError as exc:
            raise ConfigError(f"Config file not found: {path}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"Config file {path} is not valid YAML: {exc}") from exc

        if not isinstance(raw, dict):
            raise ConfigError(f"Config file {path} must contain a YAML mapping at the top level")

        return cls.from_dict(raw, base_dir=path.parent)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], base_dir: Union[str, Path] = ".") -> "Config":
        """Build a :class:`Config` from an already-parsed mapping (used by :meth:`from_yaml` and tests)."""
        base_dir = Path(base_dir)

        missing = [field for field in _REQUIRED_FIELDS if not raw.get(field)]
        if missing:
            raise ConfigError(f"Config is missing required field(s): {', '.join(missing)}")

        on_error = raw.get("on_error", "skip")
        if on_error not in _VALID_ON_ERROR:
            raise ConfigError(f"on_error must be one of {_VALID_ON_ERROR}, got {on_error!r}")

        class_mapping = raw.get("class_mapping")
        if class_mapping is not None:
            if not isinstance(class_mapping, dict):
                raise ConfigError(
                    "class_mapping must be a mapping of {source_class_name: target_class_name_or_null}"
                )
            for source, target in class_mapping.items():
                if not isinstance(source, str) or (target is not None and not isinstance(target, str)):
                    raise ConfigError(
                        f"class_mapping entry {source!r}: {target!r} must be str -> (str | null)"
                    )

        def resolve(raw_path: str) -> Path:
            candidate = Path(raw_path)
            return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()

        return cls(
            images_dir=resolve(raw["images_dir"]),
            input_labels_path=resolve(raw["input_labels_path"]),
            input_format=str(raw["input_format"]).strip().lower(),
            output_format=str(raw["output_format"]).strip().lower(),
            output_dir=resolve(raw["output_dir"]),
            class_mapping=class_mapping,
            on_error=on_error,
        )
