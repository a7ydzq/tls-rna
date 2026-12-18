import csv
import gzip
import hashlib
import itertools
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO, TextIO


def digest(path: Path, decompress: bool = False) -> str:
    with gzip.open(path, "rb") if decompress else path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def atomic_path(target: Path) -> Iterator[Path]:
    target.parent.mkdir(exist_ok=True, parents=True)
    descriptor, name = tempfile.mkstemp(dir=target.parent, suffix=target.suffix)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, data: object) -> None:
    encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    with atomic_path(path) as temporary:
        temporary.write_text(encoded + "\n", encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    content = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"Expected a record in {path.name}")
    return content


def write_table(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    iterator = iter(rows)
    first = next(iterator, None)
    if not first:
        raise ValueError(f"No columns for {path.name}")
    with atomic_path(path) as temporary:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(first), delimiter="\t", lineterminator="\n"
            )
            writer.writeheader()
            for row in itertools.chain((first,), iterator):
                if row.keys() != first.keys():
                    raise ValueError(f"Inconsistent columns in {path.name}")
                writer.writerow({k: "NE" if v is None else v for k, v in row.items()})


@contextmanager
def open_text(path: Path) -> Iterator[TextIO]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as text:
            yield text
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as text_file:
            yield text_file


def copy_limited(source: BinaryIO, target: Path, expected: int) -> None:
    remaining = expected
    with target.open("wb") as stream:
        while remaining:
            piece = source.read(min(remaining, 1024 * 1024))
            if not piece:
                raise EOFError("Incomplete transfer")
            stream.write(piece)
            remaining -= len(piece)
        if source.read(1):
            raise ValueError("Transfer exceeds registered size")
