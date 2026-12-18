import ast
import csv
import hashlib
import io
import json
import logging
import tokenize
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "follicle_review"
OUTCOMES = {"PASS", "FAIL", "BLOCKED", "NOT_RUN"}


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_file(name: str) -> Path:
    path = ROOT / name
    if Path(name).is_absolute() or not path.resolve().is_relative_to(ROOT):
        raise ValueError("External artifact reference")
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or indirect artifact {name}")
    return path


def record(name: str) -> Any:
    return json.loads(local_file(name).read_text(encoding="utf-8"))


def verify_index() -> set[str]:
    entries = record("integrity_manifest.json")["files"]
    found = set()
    for item in entries:
        name = item["file"]
        path = local_file(name)
        if name in found:
            raise ValueError("Repeated artifact")
        if item["bytes"] != path.stat().st_size:
            raise ValueError(f"Length mismatch for {name}")
        if file_hash(path) != item["sha256"]:
            raise ValueError(f"Digest mismatch for {name}")
        found.add(name)
    if not found:
        raise ValueError("Empty release index")
    return found


def published_symbols(file: Path) -> dict[str, list[int | None]]:
    parsed = ast.parse(file.read_text(encoding="utf-8"))
    declarations = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    return {
        node.name: [node.lineno, node.end_lineno]
        for node in parsed.body
        if isinstance(node, declarations)
    }


def test_index(index: set[str], outcomes: dict[str, str]) -> dict[str, str]:
    owners = {}
    for name in sorted(index):
        path = Path(name)
        if path.parent != Path("code/checks") or not path.match("test_*.py"):
            continue
        for symbol in published_symbols(local_file(name)):
            if not symbol.startswith("test_"):
                continue
            if symbol in owners:
                raise ValueError(f"Repeated test identifier {symbol}")
            owners[symbol] = name
    if owners.keys() != outcomes.keys():
        raise ValueError("Reported checks differ from the distributed test suite")
    if not set(outcomes.values()) <= OUTCOMES:
        raise ValueError("Unknown test outcome")
    return owners


def verify_links(index: set[str]) -> Counter[str]:
    mapping = record("claim_to_code.json")
    tests = record("verification_report.json")["test_cases"]
    owners = test_index(index, tests)
    known = set()
    statuses: Counter[str] = Counter()
    for claim in mapping:
        key = claim["id"]
        if not key or key in known:
            raise ValueError("Ambiguous claim identifier")
        known.add(key)
        if not claim["location"] or not claim["claim"]:
            raise ValueError(f"Incomplete statement {key}")
        status = claim["status"]
        if status not in OUTCOMES:
            raise ValueError(f"Invalid status for {key}")
        statuses[status] += 1
        for target in claim["targets"]:
            name = target["file"]
            if name not in index:
                raise ValueError(f"Unregistered implementation for {key}")
            source = local_file(name)
            symbols = published_symbols(source)
            if not target["symbols"] or not set(target["symbols"]) <= symbols.keys():
                raise ValueError(f"Unknown symbol in {name}")
            expected = {symbol: symbols[symbol] for symbol in target["symbols"]}
            if target["lines"] != expected:
                raise ValueError(f"Source lines have moved in {name}")
        for name in claim["artifacts"]:
            if name not in index:
                raise ValueError(f"Missing evidence for {key}")
        if status == "PASS" and not (claim["tests"] and claim["targets"]):
            raise ValueError(f"Unsupported positive status for {key}")
        for test in claim["tests"]:
            if test not in tests or (status == "PASS" and tests[test] != "PASS"):
                raise ValueError(f"Test evidence does not support {key}")
        if sorted({owners[test] for test in claim["tests"]}) != claim["test_files"]:
            raise ValueError(f"Test file mismatch for {key}")
    if not known:
        raise ValueError("Empty claim map")
    return statuses


def body_digest(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    block = ast.Module(body=node.body, type_ignores=[])
    payload = ast.dump(block, include_attributes=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def code_metrics(files: set[str]) -> dict[str, int]:
    substantive = 0
    statements = 0
    nonblank = 0
    functions = 0
    modules = 0
    seen: dict[str, str] = {}
    for name in sorted(files):
        if not name.endswith(".py"):
            continue
        if Path(name).parts[0] != "code":
            raise ValueError("Source outside code directory")
        modules += 1
        text = local_file(name).read_text(encoding="utf-8")
        tree = ast.parse(text)
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                raise ValueError(f"Comment found in {name}")
        lines = text.splitlines()
        nonblank += sum(bool(line.strip()) for line in lines)
        substantive += sum(any(ch.isalnum() for ch in line) for line in lines)
        for node in ast.walk(tree):
            if isinstance(node, ast.stmt):
                statements += 1
            if isinstance(node, ast.Pass) or (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and node.value.value is Ellipsis
            ):
                raise ValueError(f"Empty statement in {name}")
            if isinstance(node, ast.If) and isinstance(node.test, ast.Constant):
                raise ValueError(f"Constant conditional in {name}")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions += 1
                if len(node.body) == 1 and isinstance(node.body[0], ast.Expr):
                    if isinstance(node.body[0].value, ast.Constant):
                        raise ValueError(f"Empty function {node.name}")
                if len(node.body) >= 3:
                    key = body_digest(node)
                    if key in seen:
                        raise ValueError(f"Duplicate function bodies at {seen[key]} and {name}")
                    seen[key] = name + "." + node.name
    return {
        "python_files": modules,
        "functions": functions,
        "nonblank_lines": nonblank,
        "lines_with_letters_or_digits": substantive,
        "syntax_statements": statements,
    }


def check_imports(index: set[str]) -> set[str]:
    package = ROOT / "code" / PACKAGE
    modules = {p.stem for p in package.glob("*.py")}
    pending = ["__init__", "command"]
    visited: set[str] = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        if name not in modules:
            raise ValueError(f"Unknown local dependency {name}")
        file = package / (name + ".py")
        if file.relative_to(ROOT).as_posix() not in index:
            raise ValueError(f"Source missing from index {name}")
        tree = ast.parse(file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                pending.append(node.module.split(".")[0])
        visited.add(name)
    if visited != modules:
        raise ValueError("Unreachable modules " + ", ".join(sorted(modules - visited)))
    return visited


def check_observations() -> int:
    index = record("observations/results.json")
    for name, meta in index.items():
        file = local_file("observations/" + name)
        if file_hash(file) != meta["sha256"] or file.stat().st_size != meta["bytes"]:
            raise ValueError(f"Study output changed {name}")
    source = local_file("numerical_comparison.tsv")
    with source.open(encoding="utf-8") as stream:
        entries = list(csv.DictReader(stream, delimiter="\t"))
    checks = record("verification_report.json")["numerical_comparison"]
    if checks["cells"] != len(entries):
        raise ValueError("Incorrect comparison count")
    mismatches = sum(row["status"] != "PASS" for row in entries)
    if mismatches != checks["differences"]:
        raise ValueError("Inconsistent numerical summary")
    return len(entries)


def check_input_lineage(index: set[str]) -> None:
    source = local_file("inputs.json")
    urls = local_file("dataset_urls.txt")
    catalog = record("inputs.json")
    receipt = record("observations/file_audit.json")
    fingerprint = hashlib.sha256(source.read_bytes() + urls.read_bytes()).hexdigest()
    if fingerprint != receipt["catalog_sha256"]:
        raise ValueError("The registered inputs differ from the analysis inputs")
    roster = catalog["prostate_specimens"]
    if set(roster) != {"count", "sha256"}:
        raise ValueError("Only the aggregate specimen count and digest may be distributed")
    counts = record("observations/cohorts.json")["nuclei"]
    if counts["registered_specimens"] != roster["count"]:
        raise ValueError("Mismatch between specimen roster and annotation count")
    assets = catalog["assets"]
    files = {entry["name"] for entry in assets}
    if len(files) != len(assets):
        raise ValueError("Repeated sample file in the source inventory")
    if files.intersection(Path(item).name for item in index):
        raise ValueError("The release includes a registered raw file")
    names = [row.rsplit("/", 1)[-1] for row in urls.read_text().splitlines()]
    if any(names.count(name) != 1 for name in files):
        raise ValueError("Each sample file must have a unique source")
    matrices = {a["sample"]: a for a in assets if a["role"] == "matrix"}
    table = local_file("observations/renal_matrices.tsv")
    with table.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            sample = row["sample"]
            if sample not in matrices:
                raise ValueError("Repeated or unknown renal matrix")
            asset = matrices.pop(sample)
            if asset["series"] != row["series"] or asset["size"] != int(row["matrix_bytes"]):
                raise ValueError(f"Incorrect matrix registration for {sample}")
            if asset["sha256"] != row["matrix_sha256"]:
                raise ValueError(f"Matrix digest mismatch for {sample}")
    if matrices:
        raise ValueError("Missing renal matrix measurements")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    index = verify_index()
    check_input_lineage(index)
    statuses = verify_links(index)
    metrics = code_metrics(index)
    if metrics != record("integrity_manifest.json")["code_counts"]:
        raise ValueError("Code count mismatch")
    imported = check_imports(index)
    cells = check_observations()
    logging.info(
        "Verified %d files and %d reachable analysis modules", len(index), len(imported)
    )
    logging.info("Compared %d entries with recorded evidence", cells)
    logging.info("Claim statuses %s", dict(statuses))


if __name__ == "__main__":
    main()
