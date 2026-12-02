"""Finding and pairing images with their YOLO label files.

Layout expected (the Ultralytics convention)::

    <root>/images/<subset>/name.jpg
    <root>/labels/<subset>/name.txt

Ultralytics locates labels by substituting ``/images/`` for ``/labels/`` in the
image path, so this module reproduces that rule exactly rather than guessing.
Matching the framework's own resolution is what stops "my labels are right there"
bugs where the trainer silently sees none.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from alpr.data.grouping import build_group_index, group_key_for
from alpr.data.types import BoundingBox, ImageRecord, PairingIssues
from alpr.utils.logging import get_logger

logger = get_logger(__name__)

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


class DatasetError(RuntimeError):
    """Raised when a dataset directory is missing or unusable."""


def label_path_for(image_path: Path) -> Path:
    """Translate an image path to its label path, Ultralytics-style.

    Replaces the *last* ``images`` path component, because a root directory may
    itself legitimately contain the word (``.../plate_images/images/train/``).
    """
    parts = list(image_path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == "images":
            parts[index] = "labels"
            break
    else:
        return image_path.with_suffix(".txt")
    return Path(*parts).with_suffix(".txt")


def parse_label_file(path: Path) -> tuple[list[BoundingBox], str | None]:
    """Read a YOLO label file.

    Returns the boxes and an error string, rather than raising. One malformed
    file in twenty-four thousand should be reported and skipped, not abort the
    audit.
    """
    boxes: list[BoundingBox] = []
    try:
        content = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [], f"unreadable: {exc}"

    for lineno, line in enumerate(content.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            return boxes, f"line {lineno}: expected 5+ fields, got {len(parts)}"
        try:
            boxes.append(
                BoundingBox(
                    class_id=int(float(parts[0])),
                    cx=float(parts[1]),
                    cy=float(parts[2]),
                    w=float(parts[3]),
                    h=float(parts[4]),
                )
            )
        except ValueError as exc:
            return boxes, f"line {lineno}: {exc}"

    return boxes, None


def iter_image_files(images_dir: Path) -> Iterator[Path]:
    """Yield image files in a directory, sorted for deterministic ordering.

    Determinism matters: an unordered walk makes a seeded split irreproducible
    across machines, which defeats the point of seeding it.
    """
    if not images_dir.is_dir():
        raise DatasetError(f"images directory not found: {images_dir}")
    for path in sorted(images_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def discover(
    root: Path,
    subset: str = "train",
) -> tuple[list[ImageRecord], PairingIssues]:
    """Load every image/label pair under ``root`` for the given subset.

    Args:
        root: Dataset root containing ``images/`` and ``labels/``.
        subset: Subdirectory name, typically "train".

    Returns:
        The records, and a report of anything that failed to pair.
    """
    root = Path(root)
    images_dir = root / "images" / subset
    labels_dir = root / "labels" / subset

    image_files = list(iter_image_files(images_dir))
    if not image_files:
        raise DatasetError(f"no images found under {images_dir}")

    label_files = (
        {p for p in labels_dir.rglob("*.txt") if p.is_file()}
        if labels_dir.is_dir()
        else set()
    )

    index = build_group_index([p.name for p in image_files])

    records: list[ImageRecord] = []
    missing_labels: list[Path] = []
    unreadable: list[tuple[Path, str]] = []
    matched_labels: set[Path] = set()

    for image_path in image_files:
        label_path = label_path_for(image_path)
        if label_path in label_files:
            matched_labels.add(label_path)
            boxes, error = parse_label_file(label_path)
            if error:
                unreadable.append((label_path, error))
        else:
            label_path = None  # type: ignore[assignment]
            boxes = []
            missing_labels.append(image_path)

        records.append(
            ImageRecord(
                image_path=image_path,
                label_path=label_path,
                stem=image_path.stem,
                group_key=group_key_for(image_path.stem, index),
                boxes=tuple(boxes),
            )
        )

    orphan_labels = tuple(sorted(label_files - matched_labels))

    if missing_labels:
        logger.warning(
            "%d images have no label file; YOLO will train on them as pure "
            "background, which is rarely what you want",
            len(missing_labels),
        )
    if orphan_labels:
        logger.warning("%d label files have no matching image", len(orphan_labels))

    issues = PairingIssues(
        images_without_labels=tuple(missing_labels),
        labels_without_images=orphan_labels,
        unreadable_labels=tuple(unreadable),
    )
    return records, issues
