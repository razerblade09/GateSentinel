"""Dataset auditing.

Run this before training, every time, on every dataset. It takes seconds and it
answers the questions that otherwise get answered by a wasted five-hour run:

* How many *unique* photographs are there, as opposed to files?
* Are images and labels actually paired?
* How small are the objects, and how are they shaped?
* Are there degenerate annotations poisoning the loss?

The previous version of this project reported mAP 0.99 while validating on its
own training images. An audit would have surfaced that in the first minute.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from alpr.data.discovery import discover
from alpr.data.types import DatasetAudit, GroupRecord, ImageRecord, PairingIssues

_PERCENTILES = {"p10": 0.10, "p25": 0.25, "median": 0.50, "p75": 0.75, "p90": 0.90}

TINY_BOX_AREA = 0.01
"""Boxes below 1% of frame area. High proportions argue for higher imgsz."""


def percentiles(values: list[float]) -> dict[str, float]:
    """Nearest-rank percentiles. Empty input yields zeros rather than raising."""
    if not values:
        return dict.fromkeys(_PERCENTILES, 0.0)
    ordered = sorted(values)
    last = len(ordered) - 1
    return {
        name: ordered[min(last, int(fraction * last))]
        for name, fraction in _PERCENTILES.items()
    }


def group_records(records: list[ImageRecord]) -> list[GroupRecord]:
    """Collect image records into groups sharing a source photograph."""
    buckets: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        buckets[record.group_key].append(record)
    return [
        GroupRecord(key=key, records=tuple(members))
        for key, members in sorted(buckets.items())
    ]


def audit_records(
    root: Path,
    records: list[ImageRecord],
    issues: PairingIssues,
) -> DatasetAudit:
    """Compute statistics over already-loaded records."""
    groups = group_records(records)

    class_counts: Counter[int] = Counter()
    boxes_per_image: Counter[int] = Counter()
    shape_counts: Counter[str] = Counter()
    areas: list[float] = []
    aspects: list[float] = []
    degenerate = 0
    background = 0

    for record in records:
        boxes_per_image[len(record.boxes)] += 1
        if record.is_background:
            background += 1
        for box in record.boxes:
            class_counts[box.class_id] += 1
            if box.is_degenerate():
                degenerate += 1
                continue
            areas.append(box.area)
            aspects.append(box.aspect)
            shape_counts[box.shape().value] += 1

    tiny_fraction = (
        sum(1 for area in areas if area < TINY_BOX_AREA) / len(areas) if areas else 0.0
    )

    return DatasetAudit(
        root=root,
        image_count=len(records),
        label_count=sum(1 for r in records if r.has_label_file),
        box_count=sum(len(r.boxes) for r in records),
        group_count=len(groups),
        class_counts=dict(sorted(class_counts.items())),
        boxes_per_image=dict(sorted(boxes_per_image.items())),
        shape_counts=dict(shape_counts),
        images_per_group=dict(sorted(Counter(g.size for g in groups).items())),
        area_percentiles=percentiles(areas),
        aspect_percentiles=percentiles(aspects),
        background_count=background,
        degenerate_boxes=degenerate,
        tiny_box_fraction=tiny_fraction,
        issues=issues,
    )


def audit_dataset(root: Path, subset: str = "train") -> DatasetAudit:
    """Discover and audit a dataset in one call."""
    records, issues = discover(root, subset)
    return audit_records(Path(root), records, issues)


def format_audit(audit: DatasetAudit) -> str:
    """Render an audit as a readable report.

    Deliberately plain text: this belongs in a training log and in a thesis
    appendix, both of which are easier to trust when the numbers are legible.
    """
    lines: list[str] = []
    add = lines.append

    add(f"Dataset audit: {audit.root}")
    add("=" * 62)
    add("")
    add("VOLUME")
    add(f"  images                 {audit.image_count:>8,}")
    add(f"  label files            {audit.label_count:>8,}")
    add(f"  annotated boxes        {audit.box_count:>8,}")
    add(f"  unique source photos   {audit.group_count:>8,}")
    add(f"  duplication factor     {audit.duplication_factor:>8.2f}x")
    if audit.duplication_factor > 1.2:
        add("    ^ augmented copies present: a random split would leak.")
        add("      Split by group, never by file.")
    add("")

    add("PAIRING")
    issues = audit.issues
    add(f"  images without labels  {len(issues.images_without_labels):>8,}")
    add(f"  labels without images  {len(issues.labels_without_images):>8,}")
    add(f"  unreadable labels      {len(issues.unreadable_labels):>8,}")
    add(f"  background images      {audit.background_count:>8,}  (labelled, no boxes)")
    if issues.images_without_labels:
        add("    ^ these train as background whether or not you intended it.")
    add("")

    add("ANNOTATIONS")
    for class_id, count in audit.class_counts.items():
        add(f"  class {class_id}                {count:>8,}")
    add(f"  degenerate boxes       {audit.degenerate_boxes:>8,}")
    add("  boxes per image:")
    for count, images in audit.boxes_per_image.items():
        add(f"    {count} box(es)            {images:>8,}")
    add("")

    add("GEOMETRY")
    area = audit.area_percentiles
    add("  box area (fraction of frame)")
    add(
        f"    p10 {area['p10']:.4f}   median {area['median']:.4f}   p90 {area['p90']:.4f}"
    )
    add(f"  boxes under 1% of frame  {audit.tiny_box_fraction * 100:>6.1f}%")
    aspect = audit.aspect_percentiles
    add("  aspect ratio (w/h)")
    add(
        f"    p10 {aspect['p10']:.2f}     median {aspect['median']:.2f}"
        f"     p90 {aspect['p90']:.2f}"
    )
    total_shapes = sum(audit.shape_counts.values()) or 1
    add("  plate shape mix")
    for shape, count in sorted(
        audit.shape_counts.items(), key=lambda kv: kv[1], reverse=True
    ):
        add(f"    {shape:<14} {count:>8,}  ({count / total_shapes * 100:5.1f}%)")
    add("")

    add("GROUPING")
    add("  images per source photo:")
    for size, groups in sorted(audit.images_per_group.items()):
        add(f"    {size:>2} copies            {groups:>8,} groups")

    return "\n".join(lines)
