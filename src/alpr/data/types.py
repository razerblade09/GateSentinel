"""Core data structures for dataset handling.

These types are deliberately immutable. A dataset audit that can be mutated
after the fact is an audit you cannot trust, and a split manifest that changes
between reading and writing is how "reproducible" experiments stop being
reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class PlateShape(str, Enum):
    """Coarse plate geometry, derived from bounding-box aspect ratio.

    This matters more than it looks. A two-line plate cannot be read by a
    single-line OCR mode, so the proportion of each shape in a split directly
    determines what accuracy is achievable on it. Splits that differ in shape
    mix are not comparable.
    """

    TWO_LINE = "two_line"
    INTERMEDIATE = "intermediate"
    SINGLE_LINE = "single_line"


class Split(str, Enum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """One annotation in YOLO normalised format.

    All coordinates are fractions of image dimensions in [0, 1], which is what
    makes them invariant to resizing.
    """

    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    @property
    def area(self) -> float:
        """Fraction of the image covered. Small values mean a small object."""
        return self.w * self.h

    @property
    def aspect(self) -> float:
        """Width over height. Infinite height-zero boxes are treated as zero."""
        return self.w / self.h if self.h > 0 else 0.0

    def shape(
        self, two_line_max: float = 2.0, single_line_min: float = 3.0
    ) -> PlateShape:
        aspect = self.aspect
        if aspect < two_line_max:
            return PlateShape.TWO_LINE
        if aspect < single_line_min:
            return PlateShape.INTERMEDIATE
        return PlateShape.SINGLE_LINE

    def is_degenerate(self, min_extent: float = 1e-4) -> bool:
        """Whether the box is unusably small or outside the image.

        Degenerate boxes are a real annotation failure mode -- a stray click
        produces a near-zero box that contributes noise to the loss forever.
        """
        if self.w < min_extent or self.h < min_extent:
            return True
        return not (0.0 <= self.cx <= 1.0 and 0.0 <= self.cy <= 1.0)


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """One image, its annotations, and the group it belongs to."""

    image_path: Path
    label_path: Path | None
    stem: str
    group_key: str
    boxes: tuple[BoundingBox, ...] = ()

    @property
    def has_label_file(self) -> bool:
        return self.label_path is not None

    @property
    def is_background(self) -> bool:
        """An image with a label file containing no boxes.

        These are legitimate and useful -- they teach the detector what *is not*
        a plate. An image with no label file at all is different: that is a
        pairing failure, and YOLO will silently treat it as background too,
        which quietly poisons training.
        """
        return self.has_label_file and not self.boxes

    def dominant_shape(self) -> PlateShape | None:
        """Shape of the largest box, used as the image's stratification label."""
        if not self.boxes:
            return None
        return max(self.boxes, key=lambda b: b.area).shape()


@dataclass(frozen=True, slots=True)
class GroupRecord:
    """All images sharing one source photograph."""

    key: str
    records: tuple[ImageRecord, ...]

    @property
    def size(self) -> int:
        return len(self.records)

    def stratum(self) -> str:
        """A label combining shape and box count, for balanced splitting.

        Computed from the group's largest-box image so that every member of a
        group carries the same label -- groups are indivisible, so the label
        has to describe the group, not an individual file.
        """
        shapes = [r.dominant_shape() for r in self.records]
        present = [s for s in shapes if s is not None]
        if not present:
            return "background"
        shape = max(set(present), key=present.count)
        multi = any(len(r.boxes) > 1 for r in self.records)
        return f"{shape.value}|{'multi' if multi else 'single'}"


@dataclass(frozen=True, slots=True)
class PairingIssues:
    """Files that could not be matched into a usable image/label pair."""

    images_without_labels: tuple[Path, ...] = ()
    labels_without_images: tuple[Path, ...] = ()
    unreadable_labels: tuple[tuple[Path, str], ...] = ()


@dataclass(frozen=True, slots=True)
class DatasetAudit:
    """Everything worth knowing about a dataset before training on it."""

    root: Path
    image_count: int
    label_count: int
    box_count: int
    group_count: int
    class_counts: dict[int, int] = field(default_factory=dict)
    boxes_per_image: dict[int, int] = field(default_factory=dict)
    shape_counts: dict[str, int] = field(default_factory=dict)
    images_per_group: dict[int, int] = field(default_factory=dict)
    area_percentiles: dict[str, float] = field(default_factory=dict)
    aspect_percentiles: dict[str, float] = field(default_factory=dict)
    background_count: int = 0
    degenerate_boxes: int = 0
    tiny_box_fraction: float = 0.0
    issues: PairingIssues = field(default_factory=PairingIssues)

    @property
    def duplication_factor(self) -> float:
        """Images per unique source photograph.

        The number that matters for split design. A factor of 2.4 means a
        naive random split puts near-identical images on both sides.
        """
        return self.image_count / self.group_count if self.group_count else 0.0


@dataclass(frozen=True, slots=True)
class SplitManifest:
    """A reproducible record of which images went into which split."""

    dataset_root: Path
    seed: int
    ratios: dict[str, float]
    assignments: dict[str, tuple[str, ...]]
    group_assignments: dict[str, tuple[str, ...]]
    stratum_distribution: dict[str, dict[str, int]]

    def counts(self) -> dict[str, int]:
        return {split: len(paths) for split, paths in self.assignments.items()}

    def group_counts(self) -> dict[str, int]:
        return {split: len(keys) for split, keys in self.group_assignments.items()}
