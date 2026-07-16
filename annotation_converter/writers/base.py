"""Abstract base class shared by every format-specific writer."""

from abc import ABC, abstractmethod

from ..config import Config
from ..intermediate import IntermediateDataset


class AnnotationWriter(ABC):
    """Serializes an :class:`IntermediateDataset` to disk in one target format.

    By the time a writer runs, the dataset has already passed through the
    reader's class-mapping and error-handling logic, so a writer's only job
    is the mechanical one of emitting its format's file layout.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    @abstractmethod
    def write(self, dataset: IntermediateDataset) -> None:
        """Write ``dataset`` to ``self.config.output_dir`` in this writer's format."""
        raise NotImplementedError
