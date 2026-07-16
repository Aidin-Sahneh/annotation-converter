"""Shared pytest fixtures and small helpers used across the test suite."""

import sys
from pathlib import Path

# Make the package importable when the suite is run straight from a clone
# (e.g. on Kaggle) without a prior `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402


def write_image(path: Path, width: int, height: int) -> None:
    """Write a tiny solid-color placeholder image, just large enough to have real pixel dimensions."""
    Image.new("RGB", (width, height), color=(128, 128, 128)).save(path)
