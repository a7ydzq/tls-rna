import tarfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import BinaryIO, cast

from .sources import Asset, Catalog
from .storage import atomic_path, copy_limited


def accept_file(source: BinaryIO, asset: Asset, target: Path) -> None:
    with atomic_path(target) as tmp:
        copy_limited(source, tmp, asset.size)
        asset.check(tmp)


def select_archive(archive: Path, pending: dict[str, Asset], directory: Path) -> int:
    series = archive.name.removesuffix("_RAW.tar")
    requested = {name for name, a in pending.items() if a.series == series}
    if not requested:
        return 0
    imported = 0
    with tarfile.open(archive, mode="r:") as stream:
        for member in stream:
            path = PurePosixPath(member.name)
            name = path.name
            if name not in requested:
                continue
            if not member.isfile() or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Invalid archive member for {name}")
            asset = pending[name]
            if member.size != asset.size:
                raise ValueError(f"Unexpected member size for {name}")
            file = stream.extractfile(member)
            if file is None:
                raise ValueError(f"Missing archive content for {name}")
            with file:
                accept_file(cast(BinaryIO, file), asset, directory / name)
            requested.remove(name)
            del pending[name]
            imported += 1
            if not requested:
                break
    return imported


def import_files(
    registry: Catalog, source: Path, directory: Path, series: str | None
) -> dict[str, int]:
    if not source.is_dir():
        raise NotADirectoryError("Expected a folder containing GEO downloads")
    if series is not None:
        registry.cohort(series)
    pending = {a.name: a for a in registry.required(series)}
    counts: Counter[str] = Counter()
    for name, asset in list(pending.items()):
        target = directory / name
        if target.exists():
            asset.check(target)
            counts["present"] += 1
            del pending[name]
    archives = {a.series + "_RAW.tar" for a in pending.values()}
    packages = []
    for path in sorted(source.rglob("*")):
        if not pending:
            break
        if path.is_symlink() or not path.is_file():
            continue
        name = path.name
        if name in archives:
            packages.append(path)
        if name not in pending:
            continue
        with path.open("rb") as handle:
            accept_file(handle, pending[name], directory / name)
        counts["individual"] += 1
        del pending[name]
    for archive in packages:
        counts["archive"] += select_archive(archive, pending, directory)
    if pending:
        example = next(iter(pending))
        raise FileNotFoundError(
            f"{len(pending)} registered files unavailable, including {example}"
        )
    return dict(counts)
