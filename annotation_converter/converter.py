"""The top-level orchestrator: configuration in, converted files on disk out."""

import logging

from .config import Config
from .registry import get_reader_class, get_writer_class
from .report import ConversionReport

logger = logging.getLogger(__name__)


class Converter:
    """Runs one config-driven conversion: read -> class-map/validate -> write.

    This class does no format-specific work itself. It only resolves the
    reader and writer named by ``config.input_format`` / ``config.output_format``
    through the registry and wires them together -- which is what keeps the
    pipeline config-driven rather than hardcoded to one format pair.
    """

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self) -> ConversionReport:
        """Execute the conversion and return the run's :class:`ConversionReport`."""
        reader_cls = get_reader_class(self.config.input_format)
        writer_cls = get_writer_class(self.config.output_format)

        logger.info(
            "Converting %s -> %s (%s -> %s)",
            self.config.input_format,
            self.config.output_format,
            self.config.input_labels_path,
            self.config.output_dir,
        )

        reader = reader_cls(self.config)
        dataset = reader.read()

        writer = writer_cls(self.config)
        writer.write(dataset)

        logger.info("Conversion finished.\n%s", reader.report.summary())
        return reader.report
