"""Abstract base class shared by every format-specific reader."""

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from ..config import Config
from ..exceptions import AnnotationConverterError, UndefinedClassError
from ..intermediate import IntermediateDataset
from ..report import ConversionReport

logger = logging.getLogger(__name__)


class AnnotationReader(ABC):
    """Parses one annotation format from disk into an :class:`IntermediateDataset`.

    A concrete reader (e.g. ``COCOReader``) only has to know how to walk its
    own file format. Class-name resolution against ``config.class_mapping``
    and the skip-vs-raise error policy are implemented once, here, so every
    format enforces the same rules identically -- a reader cannot
    accidentally forget to apply the class mapping or silently swallow an
    error the config asked it to raise.
    """

    def __init__(self, config: Config) -> None:
        self.config = config
        self.report = ConversionReport()
        self._class_ids: Dict[str, int] = {}
        self._class_names: List[str] = []

    @abstractmethod
    def read(self) -> IntermediateDataset:
        """Parse the configured input and return the populated dataset."""
        raise NotImplementedError

    def _resolve_class_name(self, source_name: str) -> Optional[str]:
        """Map a raw source-format class name through ``config.class_mapping``.

        Returns the target class name to use for this annotation, or
        ``None`` if the annotation should be dropped -- either because it was
        explicitly filtered (mapped to ``null`` in the config) or because its
        source class is undefined and the configured error policy resolved
        to "skip".
        """
        mapping = self.config.class_mapping
        if mapping is None:
            return source_name
        if source_name not in mapping:
            self._handle_error(
                UndefinedClassError(
                    f"class {source_name!r} is not defined in config.class_mapping"
                ),
                reason="undefined_class",
            )
            return None
        return mapping[source_name]

    def _class_id_for(self, target_name: str) -> int:
        """Return a stable integer id for ``target_name``, assigning the next free id on first use."""
        if target_name not in self._class_ids:
            self._class_ids[target_name] = len(self._class_names)
            self._class_names.append(target_name)
        return self._class_ids[target_name]

    def _handle_error(self, exc: AnnotationConverterError, reason: str) -> None:
        """Record ``exc`` in the run's report and log it, then re-raise if ``config.on_error == "raise"``."""
        self.report.skip(reason, str(exc))
        logger.warning("%s", exc)
        if self.config.on_error == "raise":
            raise exc
