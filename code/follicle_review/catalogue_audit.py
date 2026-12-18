import csv
import gzip
import html
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from .sources import BINARY, MATURITY, NUCLEI, SPATIAL, Catalog, transfer
from .storage import atomic_path, digest, read_json


@dataclass(frozen=True)
class SeriesMetadata:
    accession: str
    title: str
    updated: str
    samples: int
    selected: int
    verified_sample_files: int
    filtered_matrices: int


def series_metadata(file: Path) -> tuple[str, str, str, dict[str, str]]:
    keys = {
        "!Series_geo_accession",
        "!Series_title",
        "!Series_last_update_date",
        "!Sample_title",
        "!Sample_geo_accession",
    }
    values: dict[str, list[str]] = {}
    with gzip.open(file, "rt", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if row and row[0] in keys:
                if row[0] in values:
                    raise ValueError("Duplicate metadata field")
                values[row[0]] = row[1:]
    if keys != values.keys():
        raise ValueError("Incomplete series metadata")
    (accession,) = values["!Series_geo_accession"]
    (title,) = values["!Series_title"]
    (updated,) = values["!Series_last_update_date"]
    ids = values["!Sample_geo_accession"]
    titles = values["!Sample_title"]
    if len(set(ids)) != len(ids) or not all(titles):
        raise ValueError("Malformed sample index")
    return accession, title, updated, dict(zip(ids, titles, strict=True))


def listed_files(path: Path, accession: str) -> dict[str, int]:
    entries: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        rows = csv.reader(handle, delimiter="\t")
        header = next(rows, [])
        if header[1:4] != ["Name", "Time", "Size"]:
            raise ValueError("Unexpected GEO file inventory")
        archive = next(rows, [])
        if archive[:2] != ["Archive", accession + "_RAW.tar"]:
            raise ValueError("Incorrect archive accession")
        for row in rows:
            if not row:
                continue
            if len(row) < 4 or row[0] != "File":
                raise ValueError("Unrecognized inventory row")
            name = row[1]
            if name in entries:
                raise ValueError("Ambiguous archive member")
            entries[name] = int(row[3])
    return entries


def prostate_specimens(samples: dict[str, str]) -> dict[str, str]:
    specimens = {}
    for accession, title in samples.items():
        match = re.fullmatch(r"PCa-Patient([0-9]+)_ICGC_[^_]+_((?:Tu|LN)[0-9]+)", title)
        if match is not None:
            donor, site = match.groups()
            specimens[accession] = f"Pat{donor}_{site}"
    if not specimens or len(set(specimens.values())) != len(specimens):
        raise ValueError("Invalid primary and lymph node specimen titles")
    return specimens


def validate_series(
    registry: Catalog, accession: str, matrix: Path, listing: Path
) -> SeriesMetadata:
    code, title, date, samples = series_metadata(matrix)
    if accession != code:
        raise ValueError("Series matrix identifier mismatch")
    entries = listed_files(listing, code)
    assets = [a for a in registry.assets if a.series == code]
    selected = {a.sample for a in assets}
    if not selected.issubset(samples):
        raise ValueError("Sample not found in series")
    for asset in assets:
        if entries.get(asset.name) != asset.size:
            raise ValueError(f"Published size differs for {asset.name}")
    if code in (MATURITY, BINARY):
        if selected != set(samples):
            raise ValueError("Unscreened renal sample")
        for sample in registry.cohort(code):
            if not samples[sample.accession].endswith(sample.stem):
                raise ValueError("Renal specimen name mismatch")
            available = any(
                name.startswith(sample.accession + "_")
                and name.endswith("_TLS_annotation.csv.gz")
                for name in entries
            )
            if available != ("annotation" in sample.assets):
                raise ValueError("Incorrect annotation availability")
    if code == SPATIAL:
        untreated = {
            k
            for k, v in samples.items()
            if v.startswith("Treatment-naïve prostate cancer sample ")
        }
        for sample in registry.cohort(code):
            if not samples[sample.accession].endswith(f"sample {sample.number}"):
                raise ValueError("Untreated specimen number mismatch")
        if untreated != selected:
            raise ValueError("Untreated primary selection mismatch")
    if code == NUCLEI:
        registry.specimens.verify(prostate_specimens(samples).values())
        if len(selected) != 1 or any(a.role != "nuclei" for a in assets):
            raise ValueError("Incorrect donor annotation scope")
    return SeriesMetadata(
        code,
        title,
        date,
        len(samples),
        len(selected),
        len(assets),
        sum(a.role == "matrix" for a in assets),
    )


def record_metadata(path: Path, accession: str) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"<title>([^<]+)</title>", text)
    version = re.search(r"\| Version ([^<]+)</span>", text)
    if not match or not version or "license-cc-by-4.0" not in text:
        raise ValueError("Missing record title, terms or version")
    if f"10.5281/zenodo.{accession}" not in text:
        raise ValueError("Zenodo identifier not found")
    title = html.unescape(match.group(1)).removesuffix(" | Zenodo")
    return {
        "accession": accession,
        "title": title,
        "version": version.group(1),
        "license": "CC BY 4.0",
    }


def metadata_paths(registry: Catalog, archive: Path) -> dict[tuple[str, str], Path]:
    extensions = {"record": ".html", "series": ".gz", "inventory": ".list"}
    return {
        (key, kind): archive / (key + extensions[kind]) for key, kind in registry.references
    }


def download_records(root: Path, registry: Catalog, archive: Path) -> None:
    paths = metadata_paths(registry, archive)
    receipts = read_json(root / "inputs.json")["sources"]
    for item in receipts:
        accession, kind = item["accession"], item["kind"]
        destination = paths[accession, kind]
        url = registry.references[accession, kind]
        if kind == "record":
            if destination.exists():
                record_metadata(destination, accession)
                continue
            with atomic_path(destination) as temp:
                with urlopen(url, timeout=60) as response:
                    final = urlsplit(response.geturl())
                    if final.netloc != urlsplit(url).netloc or final.scheme != "https":
                        raise ValueError("Unexpected record host")
                    max_size = 16 * 1024 * 1024
                    content = response.read(max_size + 1)
                    if len(content) > max_size:
                        raise ValueError("Record exceeds the page limit")
                temp.write_bytes(content)
                record_metadata(temp, accession)
        else:

            def verify(path: Path, expected: str = item["sha256"]) -> None:
                if digest(path) != expected:
                    raise ValueError("GEO inventory or matrix metadata changed")

            transfer(url, destination, item["size"], verify, 2)


def inspect_metadata(root: Path, registry: Catalog, archive: Path) -> dict[str, object]:
    paths = metadata_paths(registry, archive)
    receipts = read_json(root / "inputs.json")["sources"]
    if len(paths) != len(receipts):
        raise ValueError("Source count mismatch")
    changed = []
    for record in receipts:
        key, kind = record["accession"], record["kind"]
        path = paths[key, kind]
        if digest(path) != record["sha256"] or path.stat().st_size != record["size"]:
            changed.append(key + " " + kind)
    series = []
    records = []
    for (accession, kind), file in paths.items():
        if kind == "series":
            row = validate_series(registry, accession, file, paths[accession, "inventory"])
            series.append(asdict(row))
        elif kind == "record":
            records.append(record_metadata(file, accession))
    roles = Counter(a.role for a in registry.assets)
    return {
        "metadata_files": len(paths),
        "metadata_with_changed_bytes": changed,
        "series": series,
        "records": records,
        "registered_roles": dict(roles),
    }
