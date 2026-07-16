"""Small helpers shared by more than one reader or writer."""

from pathlib import Path
from typing import Tuple

from PIL import Image


def get_image_size(path: Path) -> Tuple[int, int]:
    """Return ``(width, height)`` for the image at ``path``.

    Uses PIL's lazy header read (:meth:`PIL.Image.open` does not decode
    pixel data until the image is used), so this is cheap even for large
    images -- it only needs to be called by formats that do not already
    embed the image dimensions in their label file (e.g. YOLO).
    """
    with Image.open(path) as img:
        return img.size
