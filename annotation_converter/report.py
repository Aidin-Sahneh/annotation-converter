"""Bookkeeping for what a conversion run did, including everything it skipped and why.

A :class:`ConversionReport` is accumulated by a reader while it parses the
source annotations, then annotated with output counts by the writer. It is
the object both the CLI and the demo/test scripts inspect to confirm a run
succeeded -- and, just as importantly, to confirm that every exception-
handling path (missing image, out-of-bounds box, undefined class) actually
fired on the expected records rather than failing silently.
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class SkipRecord:
    """One annotation or image that was not carried into the output, and why."""

    reason: str
    detail: str


@dataclass
class ConversionReport:
    """Counters and skip records for a single reader/writer pass."""

    images_total: int = 0
    images_written: int = 0
    annotations_total: int = 0
    annotations_converted: int = 0
    skipped: List[SkipRecord] = field(default_factory=list)

    def skip(self, reason: str, detail: str) -> None:
        """Record that one annotation (or image) was dropped, with a machine-readable ``reason`` code."""
        self.skipped.append(SkipRecord(reason=reason, detail=detail))

    def count_by_reason(self) -> Dict[str, int]:
        """Number of skipped records per ``reason`` code, e.g. ``{"out_of_bounds": 2}``."""
        counts: Dict[str, int] = {}
        for record in self.skipped:
            counts[record.reason] = counts.get(record.reason, 0) + 1
        return counts

    def summary(self) -> str:
        """A short, human-readable multi-line report suitable for printing to a terminal."""
        lines = [
            f"Images:      {self.images_written}/{self.images_total} written",
            f"Annotations: {self.annotations_converted}/{self.annotations_total} converted",
        ]
        by_reason = self.count_by_reason()
        if by_reason:
            lines.append(f"Skipped:     {len(self.skipped)} total")
            for reason, count in sorted(by_reason.items()):
                lines.append(f"  - {reason}: {count}")
        else:
            lines.append("Skipped:     0")
        return "\n".join(lines)
