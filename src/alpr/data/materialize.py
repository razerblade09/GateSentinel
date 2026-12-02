"""Turning a split manifest into something Ultralytics can train on.

Two output modes, because two environments need different things.

``lists``
    Writes ``train.txt`` / ``val.txt`` / ``test.txt`` containing image paths,
    which Ultralytics accepts anywhere a directory is accepted. Nothing is
    copied, so a 24k-image dataset costs a few hundred kilobytes and splitting
    can be redone in seconds. This is the default for local work.

``copy``
    Physically copies files into ``images/<split>/`` and ``labels/<split>/``.
    Slower and duplicates the data, but required on Kaggle: ``/kaggle/input`` is
    read-only, and Ultralytics writes a ``labels.cache`` file next to the labels
    directory on the first epoch. Training straight from the input mount fails
    with a permissions error that looks nothing like its cause.

The manifest stores paths relative to the dataset root and is therefore portable.
The generated ``.txt`` lists contain absolute paths and are not -- regenerate
them on each machine rather than committing them.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

import yaml

from alpr.data.discovery import label_path_for
from alpr.data.types import SplitManifest
from alpr.utils.logging import get_logger

logger = get_logger(__name__)

MaterializeMode = Literal["lists", "copy"]


def save_manifest(manifest: SplitManifest, path: Path) -> None:
    """Write the manifest as JSON.

    This is the reproducibility artifact. Commit it: given the manifest and the
    source images, anyone can rebuild the exact splits a result was measured on.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_root": str(manifest.dataset_root),
        "seed": manifest.seed,
        "ratios": manifest.ratios,
        "counts": manifest.counts(),
        "group_counts": manifest.group_counts(),
        "stratum_distribution": manifest.stratum_distribution,
        "assignments": {k: list(v) for k, v in manifest.assignments.items()},
        "group_assignments": {k: list(v) for k, v in manifest.group_assignments.items()},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("wrote split manifest: %s", path)


def load_manifest(path: Path) -> SplitManifest:
    """Read a manifest previously written by :func:`save_manifest`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return SplitManifest(
        dataset_root=Path(payload["dataset_root"]),
        seed=payload["seed"],
        ratios=payload["ratios"],
        assignments={k: tuple(v) for k, v in payload["assignments"].items()},
        group_assignments={k: tuple(v) for k, v in payload["group_assignments"].items()},
        stratum_distribution=payload["stratum_distribution"],
    )


def _write_lists(manifest: SplitManifest, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split, relative_paths in manifest.assignments.items():
        target = output_dir / f"{split}.txt"
        absolute = [
            str((manifest.dataset_root / rel).resolve()) for rel in relative_paths
        ]
        target.write_text("\n".join(absolute) + "\n", encoding="utf-8")
        written[split] = target
        logger.info("wrote %s (%d images)", target.name, len(absolute))
    return written


def _copy_tree(manifest: SplitManifest, output_dir: Path) -> dict[str, Path]:
    written: dict[str, Path] = {}
    for split, relative_paths in manifest.assignments.items():
        images_dir = output_dir / "images" / split
        labels_dir = output_dir / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        copied = 0
        for relative in relative_paths:
            source_image = manifest.dataset_root / relative
            shutil.copy2(source_image, images_dir / source_image.name)

            source_label = label_path_for(source_image)
            if source_label.is_file():
                shutil.copy2(source_label, labels_dir / source_label.name)
            copied += 1

        written[split] = images_dir
        logger.info("copied %d images into %s", copied, images_dir)
    return written


def write_dataset_yaml(
    manifest: SplitManifest,
    output_dir: Path,
    *,
    mode: MaterializeMode,
    class_names: dict[int, str],
    filename: str = "dataset.yaml",
) -> Path:
    """Emit the Ultralytics dataset descriptor for the materialised split."""
    output_dir = Path(output_dir)
    if mode == "lists":
        entries = {
            split: str((output_dir / f"{split}.txt").resolve())
            for split in manifest.assignments
        }
    else:
        entries = {split: f"images/{split}" for split in manifest.assignments}

    document: dict[str, object] = {"path": str(output_dir.resolve())}
    document.update(entries)
    document["names"] = dict(class_names)

    target = output_dir / filename
    header = (
        "# Generated by alpr.data.materialize -- do not edit by hand.\n"
        f"# seed={manifest.seed} mode={mode}\n"
        "# Regenerate with: python scripts/build_splits.py\n"
        "#\n"
        "# 'val' points at a genuinely held-out split. If you ever find yourself\n"
        "# setting val to the same path as train, stop: every metric downstream\n"
        "# of that becomes a memorisation score.\n"
    )
    target.write_text(
        header + yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )
    logger.info("wrote %s", target)
    return target


def materialize(
    manifest: SplitManifest,
    output_dir: Path,
    *,
    mode: MaterializeMode = "lists",
    class_names: dict[int, str] | None = None,
) -> Path:
    """Write the split to disk and return the path to its ``dataset.yaml``."""
    output_dir = Path(output_dir)
    names = class_names or {0: "License_Plate"}

    if mode == "lists":
        _write_lists(manifest, output_dir)
    elif mode == "copy":
        _copy_tree(manifest, output_dir)
    else:  # pragma: no cover - guarded by Literal at type-check time
        raise ValueError(f"unknown mode: {mode!r}")

    return write_dataset_yaml(manifest, output_dir, mode=mode, class_names=names)
