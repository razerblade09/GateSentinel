"""Leakage-safe, stratified train/val/test splitting.

Two constraints have to hold simultaneously, and they pull against each other.

**Group integrity (correctness).** Every image derived from the same source
photograph must land in the same split. Violating this is data leakage: the
model is graded on pictures it effectively memorised, and the score becomes
meaningless. This constraint is absolute -- it is never traded for balance.

**Stratification (comparability).** Each split should contain a similar mix of
plate shapes and box counts. If validation is 95% two-line plates and training
is 60%, the validation score measures a different task than the one being
trained, and epoch-to-epoch comparisons stop meaning anything.

The algorithm satisfies group integrity exactly and stratification approximately,
because groups are indivisible and cannot be sliced to hit an exact ratio.

Why not sklearn
---------------
``StratifiedGroupKFold`` solves this, but pulling in scikit-learn for one
function adds a large dependency to a deployment that will eventually run on an
edge device. The greedy allocator below is ~30 lines, deterministic under a
seed, and produces splits within a percent or two of target.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from alpr.data.audit import group_records
from alpr.data.types import GroupRecord, ImageRecord, SplitManifest
from alpr.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_RATIOS: dict[str, float] = {"train": 0.70, "val": 0.15, "test": 0.15}


class SplitError(RuntimeError):
    """Raised when a split cannot be produced as requested."""


def _validate_ratios(ratios: dict[str, float]) -> None:
    if not ratios:
        raise SplitError("ratios must not be empty")
    if any(value <= 0 for value in ratios.values()):
        raise SplitError(f"all ratios must be positive: {ratios}")
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise SplitError(f"ratios must sum to 1.0, got {total:.6f}")


def _allocate(
    groups: list[GroupRecord],
    ratios: dict[str, float],
    rng: random.Random,
) -> dict[str, list[GroupRecord]]:
    """Assign whole groups to splits, approaching the target image ratios.

    Each group goes to whichever split is furthest below its quota, measured as
    a fraction of target rather than an absolute count so that a small split is
    not starved by a large one.
    """
    total_images = sum(group.size for group in groups)
    targets = {split: ratio * total_images for split, ratio in ratios.items()}
    assigned: dict[str, list[GroupRecord]] = {split: [] for split in ratios}
    filled = dict.fromkeys(ratios, 0)

    # Largest groups first: placing a 6-image group after the quotas are nearly
    # met would overshoot badly, so the big decisions are made while there is
    # still room to compensate.
    ordered = sorted(groups, key=lambda g: (-g.size, g.key))
    rng.shuffle(ordered)
    ordered.sort(key=lambda g: -g.size)

    for group in ordered:
        split = min(filled, key=lambda s: (filled[s] / targets[s]) if targets[s] else 1.0)
        assigned[split].append(group)
        filled[split] += group.size

    return assigned


def split_records(
    records: list[ImageRecord],
    dataset_root: Path,
    *,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> SplitManifest:
    """Produce a reproducible, leakage-safe split.

    Args:
        records: All image records for the dataset.
        dataset_root: Root the manifest's paths are recorded relative to.
        ratios: Split proportions by image count. Must sum to 1.0.
        seed: Controls shuffling. The same seed always yields the same split.

    Returns:
        A :class:`SplitManifest` recording the assignment and its provenance.
    """
    ratios = dict(ratios or DEFAULT_RATIOS)
    _validate_ratios(ratios)

    if not records:
        raise SplitError("no records to split")

    groups = group_records(records)
    if len(groups) < len(ratios):
        raise SplitError(
            f"only {len(groups)} source groups for {len(ratios)} splits; "
            "the dataset is too small to divide without leakage"
        )

    # Stratify by shape and multi-plate status, then allocate within each
    # stratum independently so every split sees the same mix.
    by_stratum: dict[str, list[GroupRecord]] = defaultdict(list)
    for group in groups:
        by_stratum[group.stratum()].append(group)

    assignments: dict[str, list[str]] = {split: [] for split in ratios}
    group_assignments: dict[str, list[str]] = {split: [] for split in ratios}
    distribution: dict[str, dict[str, int]] = {split: {} for split in ratios}

    for stratum, stratum_groups in sorted(by_stratum.items()):
        # Seed per stratum so adding a stratum does not reshuffle the others.
        rng = random.Random(f"{seed}:{stratum}")
        allocated = _allocate(stratum_groups, ratios, rng)

        for split, split_groups in allocated.items():
            count = 0
            for group in split_groups:
                group_assignments[split].append(group.key)
                for record in group.records:
                    relative = record.image_path.relative_to(dataset_root).as_posix()
                    assignments[split].append(relative)
                    count += 1
            distribution[split][stratum] = count

    for split, paths in assignments.items():
        if not paths:
            logger.warning(
                "split %r is empty; too few source groups to fill every split", split
            )

    manifest = SplitManifest(
        dataset_root=dataset_root,
        seed=seed,
        ratios=ratios,
        assignments={split: tuple(sorted(paths)) for split, paths in assignments.items()},
        group_assignments={
            split: tuple(sorted(keys)) for split, keys in group_assignments.items()
        },
        stratum_distribution=distribution,
    )

    verify_no_leakage(manifest)
    return manifest


def verify_no_leakage(manifest: SplitManifest) -> None:
    """Assert that no source group appears in more than one split.

    Called automatically after every split. This is cheap and catches the one
    error that silently invalidates every number the project will ever report,
    so it runs in production rather than only in tests.
    """
    seen: dict[str, str] = {}
    for split, keys in manifest.group_assignments.items():
        for key in keys:
            if key in seen:
                raise SplitError(
                    f"leakage: source group {key!r} is in both {seen[key]!r} "
                    f"and {split!r}"
                )
            seen[key] = split

    all_images = [path for paths in manifest.assignments.values() for path in paths]
    if len(all_images) != len(set(all_images)):
        raise SplitError("leakage: the same image appears in more than one split")


def format_split(manifest: SplitManifest) -> str:
    """Render a split manifest as a readable report."""
    lines: list[str] = []
    add = lines.append

    counts = manifest.counts()
    group_counts = manifest.group_counts()
    total = sum(counts.values()) or 1

    add(f"Split manifest (seed={manifest.seed})")
    add("=" * 62)
    add("")
    add(f"  {'split':<8} {'images':>9} {'actual':>8} {'target':>8} {'groups':>9}")
    for split in manifest.ratios:
        actual = counts[split] / total
        add(
            f"  {split:<8} {counts[split]:>9,} {actual * 100:>7.1f}% "
            f"{manifest.ratios[split] * 100:>7.1f}% {group_counts[split]:>9,}"
        )
    add("")
    add("  stratum mix (share of each split)")
    strata = sorted({s for dist in manifest.stratum_distribution.values() for s in dist})
    header = "    " + f"{'stratum':<26}" + "".join(f"{s:>9}" for s in manifest.ratios)
    add(header)
    for stratum in strata:
        row = f"    {stratum:<26}"
        for split in manifest.ratios:
            count = manifest.stratum_distribution[split].get(stratum, 0)
            share = count / counts[split] * 100 if counts[split] else 0.0
            row += f"{share:>8.1f}%"
        add(row)
    add("")
    add("  no source group appears in more than one split (verified)")

    return "\n".join(lines)
