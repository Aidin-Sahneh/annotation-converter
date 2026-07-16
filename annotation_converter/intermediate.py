"""The intermediate representation (IR) that every reader produces and every
writer consumes.

Decoupling readers/writers through a single shared, strictly-validated
in-memory structure means adding a new format only requires one new reader
and/or writer class -- no pairwise (N x M) conversion code.
"""

from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass(frozen=True)
class NormalizedBBox:
    """An axis-aligned bounding box in center-size form, with every
    coordinate normalized to ``[0, 1]`` by the owning image's width/height.

    This is the canonical box representation used throughout the pipeline
    (matching the YOLO ``cx, cy, w, h`` convention), so writers that already
    use this convention can emit it directly, and writers that need an
    absolute or corner-form box can derive one on demand.
    """

    cx: float
    cy: float
    w: float
    h: float

    def __post_init__(self) -> None:
        for name, value in (("cx", self.cx), ("cy", self.cy), ("w", self.w), ("h", self.h)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"NormalizedBBox.{name}={value!r} is outside the valid [0, 1] range")
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError(
                f"NormalizedBBox must have positive width/height, got w={self.w!r}, h={self.h!r}"
            )

    def to_absolute_xywh(self, image_width: int, image_height: int) -> Tuple[float, float, float, float]:
        """Return ``(x_min, y_min, width, height)`` in absolute pixels (COCO's bbox convention)."""
        abs_w = self.w * image_width
        abs_h = self.h * image_height
        x_min = self.cx * image_width - abs_w / 2
        y_min = self.cy * image_height - abs_h / 2
        return (x_min, y_min, abs_w, abs_h)

    @classmethod
    def from_absolute_xywh(
        cls, x: float, y: float, w: float, h: float, image_width: int, image_height: int
    ) -> "NormalizedBBox":
        """Build from an absolute-pixel, top-left-corner + size box (COCO's ``bbox`` field).

        Callers are responsible for clamping ``x, y, w, h`` to the image
        bounds beforehand; this constructor's own ``[0, 1]`` validation is the
        last line of defense, not the primary bounds check.
        """
        cx = (x + w / 2) / image_width
        cy = (y + h / 2) / image_height
        return cls(cx=cx, cy=cy, w=w / image_width, h=h / image_height)


@dataclass
class Annotation:
    """One labeled object: a class assignment plus its normalized box."""

    class_id: int
    bbox: NormalizedBBox


@dataclass
class ImageRecord:
    """One image and every :class:`Annotation` that belongs to it.

    ``annotations`` may legitimately be empty -- an image with no labeled
    objects (a background image, or one whose objects were all filtered out
    by the class mapping) is still a valid record.
    """

    file_name: str
    width: int
    height: int
    annotations: List[Annotation] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"ImageRecord {self.file_name!r} must have positive dimensions, "
                f"got width={self.width!r}, height={self.height!r}"
            )


@dataclass
class IntermediateDataset:
    """The full in-memory dataset a reader produces and a writer consumes.

    ``class_names`` is the authoritative, index-ordered class list: an
    :class:`Annotation`'s ``class_id`` is its position in this list.
    """

    class_names: List[str]
    images: List[ImageRecord] = field(default_factory=list)

    def class_id_for(self, name: str) -> int:
        """Return the ``class_id`` for ``name``, raising ``ValueError`` if it is unknown."""
        return self.class_names.index(name)

    @property
    def num_annotations(self) -> int:
        """Total number of annotations across every image."""
        return sum(len(image.annotations) for image in self.images)
