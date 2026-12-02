"""Deriving the group key that prevents data leakage.

The problem
-----------
A split is only meaningful if the validation images are genuinely unseen. If an
augmented copy of a training photo lands in validation, the model is graded on
something it effectively memorised, and the score is inflated for reasons that
have nothing to do with generalisation.

This dataset has augmented copies produced in *two separate passes*, and both
are encoded in the filename:

1. **Offline augmentation**, applied before the data reached Roboflow. It shows
   up as a prefix on the stem::

       quandoi0, brightnessquandoi0, rotatequandoi0, cropquandoi0, boderquandoi0

   Five files, one photograph. (``boder`` is a misspelling of "border" in the
   original dataset -- kept as-is because that is what the filenames say.)

2. **Roboflow augmentation**, which appends ``_jpg.rf.<hash>``::

       quandoi0_jpg.rf.2dcf9d9f273cec58da4f0ce127e72bfd.jpg

Strip only the Roboflow layer and the offline siblings still leak. Both must go.

Why the two-pass design
-----------------------
Blindly stripping any stem beginning with ``crop`` would also mangle an unrelated
photo legitimately named ``cropland_12``. So prefixes are removed only when the
remainder is *itself* an observed stem in this dataset -- if ``quandoi0`` exists,
``cropquandoi0`` is a variant of it; if nothing called ``land_12`` exists, then
``cropland_12`` stands alone. That requires seeing all stems first, hence
:func:`build_group_index` rather than a pure per-filename function.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from alpr.utils.logging import get_logger

logger = get_logger(__name__)

# Roboflow's export suffix: "<stem>_<ext>.rf.<32-hex>".
_ROBOFLOW_SUFFIX = re.compile(
    r"_(?:jpg|jpeg|png|bmp|webp)\.rf\.[0-9a-fA-F]+$", re.IGNORECASE
)

# Windows' duplicate-file marker, e.g. "photo (1)".
_COPY_SUFFIX = re.compile(r"\s*\(\d+\)$")

# Offline augmentation prefixes observed in this dataset.
DEFAULT_AUG_PREFIXES: tuple[str, ...] = (
    "brightness",
    "rotate",
    "crop",
    "boder",
    "border",
)


def strip_export_suffixes(stem: str) -> str:
    """Remove Roboflow and Windows-copy suffixes from a filename stem.

    >>> strip_export_suffixes("quandoi0_jpg.rf.2dcf9d9f273cec58da4f0ce127e72bfd")
    'quandoi0'
    >>> strip_export_suffixes("CarLongPlate248 (1)")
    'CarLongPlate248'
    """
    stem = _ROBOFLOW_SUFFIX.sub("", stem)
    stem = _COPY_SUFFIX.sub("", stem)
    return stem.strip()


def _peel_prefixes(stem: str, known: frozenset[str], prefixes: tuple[str, ...]) -> str:
    """Repeatedly remove augmentation prefixes while the remainder is known.

    Loops because nothing prevents stacked prefixes such as
    ``brightnessrotatefoo``. Each removal must land on an observed stem, so the
    peel stops as soon as it would invent a name.
    """
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if len(stem) > len(prefix) and stem.lower().startswith(prefix):
                candidate = stem[len(prefix) :]
                if candidate in known:
                    stem = candidate
                    changed = True
                    break
    return stem


def build_group_index(
    filenames: Iterable[str],
    *,
    aug_prefixes: tuple[str, ...] = DEFAULT_AUG_PREFIXES,
) -> dict[str, str]:
    """Map each filename stem to the group key identifying its source photo.

    Args:
        filenames: File names or stems. Extensions are tolerated and ignored.
        aug_prefixes: Offline augmentation prefixes to peel.

    Returns:
        ``{original_stem: group_key}``. Files sharing a source photograph share
        a key and must therefore land in the same split.
    """
    stems = []
    for name in filenames:
        stem = name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".txt"):
            if stem.lower().endswith(ext):
                stem = stem[: -len(ext)]
                break
        stems.append(stem)

    base_by_stem = {stem: strip_export_suffixes(stem) for stem in stems}
    known_bases = frozenset(base_by_stem.values())

    index: dict[str, str] = {}
    for stem, base in base_by_stem.items():
        index[stem] = _peel_prefixes(base, known_bases, aug_prefixes).lower()

    collapsed = len(known_bases) - len(set(index.values()))
    if collapsed:
        logger.info(
            "offline augmentation detected: %d stems merged into their source groups",
            collapsed,
        )
    return index


def group_key_for(stem: str, index: dict[str, str]) -> str:
    """Look up a stem's group key, falling back to a suffix-stripped form.

    The fallback keeps the function total: an unseen stem still gets a stable,
    deterministic key rather than raising in the middle of a training run.
    """
    if stem in index:
        return index[stem]
    return strip_export_suffixes(stem).lower()
