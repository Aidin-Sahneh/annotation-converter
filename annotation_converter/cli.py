"""Command-line entry point: ``python -m annotation_converter --config path/to/config.yaml``."""

import argparse
import logging
import sys
from typing import List, Optional

from .config import Config
from .converter import Converter
from .exceptions import AnnotationConverterError


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI's argument parser."""
    parser = argparse.ArgumentParser(
        prog="annotation-convert",
        description=(
            "Convert an object-detection annotation dataset between formats, "
            "as directed by a YAML config file."
        ),
    )
    parser.add_argument("--config", required=True, type=str, help="Path to the pipeline's YAML config file.")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable INFO-level logging (default: WARNING)."
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point. Returns a process exit code (0 on success, 1 on a handled error)."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s:%(name)s: %(message)s",
    )

    try:
        config = Config.from_yaml(args.config)
        report = Converter(config).run()
    except AnnotationConverterError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(report.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
