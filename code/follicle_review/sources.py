import hashlib
import re
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, cast
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from .storage import atomic_path, copy_limited, digest, read_json

MATURITY = "GSE273952"
BINARY = "GSE175540"
NUCLEI = "GSE271675"
SPATIAL = "GSE278936"
SERIES = (MATURITY, BINARY, NUCLEI, SPATIAL)
SUFFIXES = {
    "matrix": "_filtered_feature_bc_matrix.h5",
    "positions": "_tissue_positions_list.csv.gz",
    "annotation": "_TLS_annotation.csv.gz",
    "barcodes": "_barcodes.tsv.gz",
    "nuclei": ".csv.gz",
}


@dataclass(frozen=True)
class Asset:
    series: str
    sample: str
    role: str
    name: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        if self.series not in SERIES or not re.fullmatch(r"GSM\d+", self.sample):
            raise ValueError("Unrecognized accession")
        if not re.fullmatch(r"[\w.-]+", self.name) or not self.name.startswith(
            self.sample + "_"
        ):
            raise ValueError("Invalid sample filename")
        if self.role not in SUFFIXES or not self.name.endswith(SUFFIXES[self.role]):
            raise ValueError("Filename and role disagree")
        if self.size <= 0 or not self.sha256:
            raise ValueError("Missing size or digest")
        if not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError("Invalid SHA-256 digest")

    @property
    def stem(self) -> str:
        return self.name.removeprefix(self.sample + "_").removesuffix(SUFFIXES[self.role])

    def check(self, path: Path) -> None:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(self.name)
        if path.stat().st_size != self.size:
            raise ValueError(f"Length mismatch for {self.name}")
        if digest(path) != self.sha256:
            raise ValueError(f"SHA-256 mismatch for {self.name}")


@dataclass(frozen=True)
class Sample:
    series: str
    accession: str
    stem: str
    assets: dict[str, Asset]

    def file(self, directory: Path, role: str) -> Path:
        asset = self.assets.get(role)
        if asset is None:
            raise ValueError(f"{self.accession} has no registered {role} file")
        return directory / asset.name

    @property
    def number(self) -> int:
        if self.series not in (MATURITY, SPATIAL):
            raise ValueError("No numeric section index")
        prefix = "P_" if self.series == MATURITY else "TRNA_"
        if not self.stem.startswith(prefix):
            raise ValueError("Not a primary tissue section")
        return int(self.stem.removeprefix(prefix))


def group_assets(assets: tuple[Asset, ...]) -> tuple[Sample, ...]:
    grouped: dict[str, dict[str, Asset]] = defaultdict(dict)
    for asset in assets:
        if asset.role in grouped[asset.sample]:
            raise ValueError("Duplicate role in one sample")
        grouped[asset.sample][asset.role] = asset
    result = []
    for sample, group in sorted(grouped.items()):
        pairs = {(a.series, a.stem) for a in group.values()}
        if len(pairs) != 1:
            raise ValueError("Inconsistent specimen names")
        series, stem = pairs.pop()
        roles = set(group)
        if series == NUCLEI:
            valid = roles == {"nuclei"} and sample == "GSM8381648"
        elif series == SPATIAL:
            valid = roles == {"positions", "barcodes"} and stem.startswith("TRNA_")
        else:
            valid = (
                "positions" in roles
                and "matrix" in roles
                and roles <= {"matrix", "annotation", "positions"}
            )
        if not valid:
            raise ValueError(f"Invalid asset combination in {sample}")
        result.append(Sample(series, sample, stem, group))
    return tuple(result)


@dataclass(frozen=True)
class SpecimenRoster:
    count: int
    sha256: str

    def __post_init__(self) -> None:
        if self.count <= 0 or not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError("Invalid series roster summary")

    def verify(self, names: Collection[str]) -> None:
        if len(names) != self.count or len(set(names)) != self.count:
            raise ValueError("Specimen count differs from the registered series")
        if any(not re.fullmatch(r"Pat[0-9]+_(Tu|LN)[0-9]+", name) for name in names):
            raise ValueError("Invalid specimen label")
        roster = "\n".join(sorted(names)).encode("ascii")
        if hashlib.sha256(roster).hexdigest() != self.sha256:
            raise ValueError("Specimens differ from the registered series")


@dataclass(frozen=True)
class Catalog:
    assets: tuple[Asset, ...]
    samples: tuple[Sample, ...]
    links: dict[str, str]
    fingerprint: str
    references: dict[tuple[str, str], str]
    specimens: SpecimenRoster

    def cohort(self, series: str) -> tuple[Sample, ...]:
        subset = tuple(s for s in self.samples if s.series == series)
        if not subset:
            raise ValueError(f"Missing {series}")
        if series in (MATURITY, SPATIAL):
            if len({s.number for s in subset}) != len(subset):
                raise ValueError("Duplicate section identifier")
            return tuple(sorted(subset, key=lambda s: s.number))
        return subset

    def required(self, series: str | None = None) -> Iterator[Asset]:
        for asset in self.assets:
            if series is None or asset.series == series:
                yield asset


def catalog(root: Path) -> Catalog:
    inventory = root / "inputs.json"
    urls = root / "dataset_urls.txt"
    data = read_json(inventory)
    assets = tuple(Asset(**row) for row in data["assets"])
    files = {a.name for a in assets}
    sources = {(entry["accession"], entry["kind"]) for entry in data["sources"]}
    references: dict[tuple[str, str], str] = {}
    links: dict[str, str] = {}
    records = urls.read_text(encoding="utf-8").splitlines()
    if len(set(records)) != len(records):
        raise ValueError("Duplicate data links")
    for url in records:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.query or parts.fragment:
            raise ValueError("Expected a direct HTTPS record")
        path = Path(parts.path)
        if parts.netloc == "zenodo.org" and path.parent.name == "records":
            references[path.name, "record"] = url
        elif parts.netloc != "ftp.ncbi.nlm.nih.gov":
            raise ValueError("Unknown data provider")
        elif path.name in files and path.name.startswith(path.parent.parent.name + "_"):
            if path.name in links:
                raise ValueError("Multiple locations for one sample file")
            links[path.name] = url
        elif path.name == "filelist.txt":
            references[path.parent.parent.name, "inventory"] = url
        elif path.name.endswith("_series_matrix.txt.gz"):
            references[path.parent.parent.name, "series"] = url
        else:
            raise ValueError("Unregistered data link")
    if (
        references.keys() != sources
        or links.keys() != files
        or len(records) != len(files) + len(sources)
    ):
        raise ValueError("Missing source or sample link")
    key = hashlib.sha256(inventory.read_bytes() + urls.read_bytes()).hexdigest()
    specimens = SpecimenRoster(**data["prostate_specimens"])
    return Catalog(assets, group_assets(assets), links, key, references, specimens)


def transfer(
    url: str, target: Path, size: int, validate: Callable[[Path], None], retries: int
) -> str:
    if retries < 0 or size < 1:
        raise ValueError("Invalid download parameters")
    if target.exists():
        validate(target)
        return "present"
    with atomic_path(target) as temp:
        for attempt in range(retries + 1):
            try:
                with urlopen(url, timeout=120) as response:
                    final = urlsplit(response.geturl())
                    if final.scheme != "https" or final.netloc != urlsplit(url).netloc:
                        raise ValueError("Unexpected transfer host")
                    copy_limited(cast(BinaryIO, response), temp, size)
                validate(temp)
                break
            except (URLError, TimeoutError, EOFError, ConnectionError):
                if attempt == retries:
                    raise
                time.sleep(2**attempt)
    return "retrieved"


def retrieve(asset: Asset, url: str, directory: Path, retries: int) -> str:
    return transfer(url, directory / asset.name, asset.size, asset.check, retries)


def acquire(
    registry: Catalog, directory: Path, workers: int, series: str | None = None
) -> dict[str, int]:
    if workers < 1 or workers > 8:
        raise ValueError("Choose between one and eight workers")
    if series is not None and series not in SERIES:
        raise ValueError("Unsupported series")
    assets = list(registry.required(series))
    counts = {"present": 0, "retrieved": 0}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [
            pool.submit(retrieve, asset, registry.links[asset.name], directory, 2)
            for asset in assets
        ]
        for future in tasks:
            counts[future.result()] += 1
    return counts


def inspect_assets(registry: Catalog, directory: Path) -> dict[str, object]:
    report: dict[str, object] = {"catalog_sha256": registry.fingerprint}
    for series in SERIES:
        assets = list(registry.required(series))
        for asset in assets:
            asset.check(directory / asset.name)
        report[series] = {
            "samples": len(registry.cohort(series)),
            "files": len(assets),
            "bytes": sum(a.size for a in assets),
        }
    return report


def paper_subset(registry: Catalog, selected: set[str]) -> dict[str, object]:
    subset = [
        a
        for a in registry.assets
        if (a.series == MATURITY and a.sample in selected) or a.series == SPATIAL
    ]
    return {
        "files": len(subset),
        "bytes": sum(a.size for a in subset),
        "members": [asdict(a) for a in subset],
    }
