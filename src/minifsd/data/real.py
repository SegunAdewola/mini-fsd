"""The real-photo split, frozen by hash (P5).

    pixi run python -m minifsd.data.real

The labelled photos sit in one folder per floor, as the P3 tool left them:

    raw/floor-15/PXL_....jpg   validation: models are picked on these
    raw/floor-14/PXL_....jpg   test, used once for the final numbers
    raw/floor-02/PXL_....jpg   test, if labelled before the report

freeze() lists every labelled photo with its SHA-256. The manifest is
committed, so the test set can't change unseen: load() refuses a test photo
that isn't in it, one whose bytes changed, and one that went missing.

Floors are frozen as they are labelled (P5a): floor 14 is scored before floor
2 is shot. refreeze() keeps every frozen entry as it was, adds only floors the
manifest doesn't have, and refuses if a frozen floor changed in any way.
load(floor="14") scores one test floor, so a floor still being labelled
doesn't block the others.
Validation needs no manifest, so models can be scored on floor 15 while it
is still being labelled.
"""

import argparse
import collections
import dataclasses
import hashlib
import json
import pathlib
from collections.abc import Iterator, Sequence

import cv2
import numpy as np

from minifsd.data import real_labels
from minifsd.eval import detection

SPLITS = {"floor-15": "val", "floor-14": "test", "floor-02": "test"}
# 4:3, like the photos and like NYUv2's frames, so the harness's timings on
# real photos compare with its NYUv2 ones. The masks are drawn at full size.
SIZE = (640, 480)
_CHUNK = 1 << 20


@dataclasses.dataclass(frozen=True)
class Entry:
    """One frozen photo. file is relative to the photo root."""

    file: str
    floor: str
    split: str
    width: int
    height: int
    sha256: str


@dataclasses.dataclass(frozen=True, eq=False)
class Sample:
    """One real photo with its floor mask, as the harness scores it.

    Attributes:
        index: Position in the split, in file name order.
        file: The photo, relative to the photo root.
        rgb: (H, W, 3) uint8.
        floor: (H, W) bool, True on the floor.
        labeled: (H, W) bool, all True: every pixel was labelled.
        truth: The hand-drawn boxes, scaled with the photo, for scoring
            detectors on the same photos.
    """

    index: int
    file: str
    rgb: np.ndarray
    floor: np.ndarray
    labeled: np.ndarray
    truth: list[detection.Truth] = dataclasses.field(default_factory=list)


def sha256(path: pathlib.Path) -> str:
    """The file's SHA-256 in hex."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _floors(
    root: pathlib.Path, split: str | None = None, floor: str | None = None
) -> list[str]:
    """The floor folders that exist under root, optionally of one split.

    floor, such as "14", keeps only that floor's folder.
    """
    return sorted(
        name
        for name, s in SPLITS.items()
        if (root / name).is_dir()
        and split in (None, s)
        and floor in (None, name.removeprefix("floor-"))
    )


def freeze(root: pathlib.Path) -> list[Entry]:
    """Lists every photo under root's floor folders, in file order.

    Raises:
        ValueError: If a photo has no labels yet, or the photos aren't all
            one size.
    """
    return _one_size(_entries(root, _floors(root)))


def refreeze(root: pathlib.Path, manifest: pathlib.Path) -> list[Entry]:
    """The manifest's entries as they were, then any floor it lacks.

    Without a manifest this is freeze(root).

    Raises:
        ValueError: If a frozen photo's bytes changed or a photo was added
            to a frozen floor, besides freeze()'s reasons.
        FileNotFoundError: For a frozen photo that is gone.
    """
    if not manifest.exists():
        return freeze(root)
    frozen = read_manifest(manifest)
    for entry in frozen:
        if sha256(root / entry.file) != entry.sha256:
            raise ValueError(f"photo changed since freezing: {entry.file}")
    done = {e.floor for e in frozen}
    known = {e.file for e in frozen}
    added = sorted(
        f"{folder}/{p.name}"
        for folder in _floors(root)
        if folder.removeprefix("floor-") in done
        for p in real_labels.photos(root / folder)
        if f"{folder}/{p.name}" not in known
    )
    if added:
        raise ValueError(f"photos added to a frozen floor: {added}")
    new = [f for f in _floors(root) if f.removeprefix("floor-") not in done]
    return _one_size(frozen + _entries(root, new))


def _one_size(entries: list[Entry]) -> list[Entry]:
    """The entries, if their photos are all one size.

    Raises:
        ValueError: If they aren't.
    """
    sizes = {(e.width, e.height) for e in entries}
    if len(sizes) > 1:
        raise ValueError(f"photos come in more than one size: {sorted(sizes)}")
    return entries


def _entries(root: pathlib.Path, folders: Sequence[str]) -> list[Entry]:
    """The entries for the photos in these floor folders, in file order.

    Raises:
        ValueError: If a photo has no labels yet.
    """
    entries = []
    for folder in folders:
        todo = real_labels.unlabelled(root / folder)
        if todo:
            names = ", ".join(p.name for p in todo)
            raise ValueError(f"{folder} has unlabelled photos: {names}")
        for photo in real_labels.photos(root / folder):
            labels = real_labels.load(photo)
            assert labels is not None  # checked above
            height, width = labels.floor.shape
            entries.append(
                Entry(
                    file=f"{folder}/{photo.name}",
                    floor=folder.removeprefix("floor-"),
                    split=SPLITS[folder],
                    width=width,
                    height=height,
                    sha256=sha256(photo),
                )
            )
    return entries


def write_manifest(entries: list[Entry], path: pathlib.Path) -> None:
    """Writes the entries as JSON, one photo per line for readable diffs."""
    lines = ",\n".join(" " + json.dumps(dataclasses.asdict(e)) for e in entries)
    path.write_text("[\n" + lines + "\n]\n")


def read_manifest(path: pathlib.Path) -> list[Entry]:
    """The entries write_manifest wrote."""
    return [Entry(**e) for e in json.loads(path.read_text())]


def shrink_mask(floor: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A bool mask shrunk to size (width, height), still bool.

    Area averaging, then a majority vote per output pixel, so the floor's
    share of the image barely moves.
    """
    share = cv2.resize(
        floor.astype(np.float32), size, interpolation=cv2.INTER_AREA
    )
    return np.asarray(share >= 0.5)


def _test_photos(
    root: pathlib.Path, manifest: pathlib.Path | None, floor: str | None
) -> list[pathlib.Path]:
    """The test photos, each checked against the manifest.

    floor, such as "14", checks and returns only that floor's photos.

    Raises:
        ValueError: Without a manifest, or for a photo on disk that isn't in
            it or whose bytes changed.
        FileNotFoundError: For a frozen photo that is gone.
    """
    if manifest is None:
        raise ValueError("the test split needs the frozen manifest")
    frozen = {
        e.file: e
        for e in read_manifest(manifest)
        if e.split == "test" and floor in (None, e.floor)
    }
    on_disk = {
        f"{folder}/{p.name}"
        for folder in _floors(root, "test", floor)
        for p in real_labels.photos(root / folder)
    }
    extra = sorted(on_disk - frozen.keys())
    if extra:
        raise ValueError(f"test photos not in the manifest: {extra}")
    for file, entry in sorted(frozen.items()):
        path = root / file
        if not path.exists():
            raise FileNotFoundError(f"frozen test photo is gone: {file}")
        if sha256(path) != entry.sha256:
            raise ValueError(f"test photo changed since freezing: {file}")
    return [root / file for file in sorted(frozen)]


def load(
    root: pathlib.Path,
    split: str,
    manifest: pathlib.Path | None,
    size: tuple[int, int] = SIZE,
    limit: int | None = None,
    floor: str | None = None,
) -> Iterator[Sample]:
    """Streams a split's labelled photos and masks, shrunk to size.

    Args:
        root: The folder holding the floor folders.
        split: "val" or "test".
        manifest: The frozen manifest; the test split refuses to load
            without it. Val ignores it and skips photos not yet labelled.
        size: (width, height) of the samples.
        limit: Stop after this many.
        floor: Only this floor of the split, such as "14".

    Raises:
        ValueError: For an unknown split, a floor outside it, or a test
            photo the manifest doesn't vouch for (see _test_photos).
    """
    if split not in set(SPLITS.values()):
        raise ValueError(f"split must be val or test, got {split!r}")
    if floor is not None and SPLITS.get(f"floor-{floor}") != split:
        raise ValueError(f"not a {split} floor: {floor!r}")
    if split == "test":
        paths = _test_photos(root, manifest, floor)
    else:
        paths = [
            p
            for folder in _floors(root, "val", floor)
            for p in real_labels.photos(root / folder)
            if real_labels.load(p) is not None
        ]
    for index, path in enumerate(paths[:limit]):
        labels = real_labels.load(path)
        if labels is None:
            raise FileNotFoundError(f"no labels for {path}")
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(f"can't read {path}")
        rgb = cv2.resize(
            cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
            size,
            interpolation=cv2.INTER_AREA,
        )
        mask = shrink_mask(labels.floor, size)
        # Boxes were drawn on the full photo; shrink them as the photo was.
        sx, sy = size[0] / bgr.shape[1], size[1] / bgr.shape[0]
        truth = [
            detection.Truth(b.category, b.x * sx, b.y * sy, b.w * sx, b.h * sy)
            for b in labels.boxes
        ]
        yield Sample(
            index=index,
            file=str(path.relative_to(root)),
            rgb=rgb,
            floor=mask,
            labeled=np.ones_like(mask),
            truth=truth,
        )


def main(argv: Sequence[str] | None = None) -> None:
    """Freezes new floors under --root into the manifest at --out.

    Floors already in it stay as they were (see refreeze).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--root", type=pathlib.Path, default=pathlib.Path("data/real/raw")
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("docs/real-photo-manifest.json"),
    )
    args = parser.parse_args(argv)
    entries = refreeze(args.root, args.out)
    write_manifest(entries, args.out)
    counts = collections.Counter((e.floor, e.split) for e in entries)
    for (floor, split), n in sorted(counts.items(), key=lambda c: c[0][0]):
        print(f"floor {floor} ({split}): {n}")
    print(f"froze {len(entries)} photos to {args.out}")


if __name__ == "__main__":
    main()
