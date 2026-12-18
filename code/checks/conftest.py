from pathlib import Path

import pytest

from follicle_review.protocol import read_protocol
from follicle_review.sources import catalog
from follicle_review.study import Study, run


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--geo", type=Path, default=None, help="Directory of registered GEO files")


@pytest.fixture(scope="session")
def root() -> Path:
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def geo(pytestconfig: pytest.Config) -> Path:
    data = pytestconfig.getoption("geo")
    if data is None:
        pytest.skip("Raw GEO data directory not supplied")
    if not isinstance(data, Path) or not data.is_dir():
        pytest.fail("GEO data unavailable")
    return data


@pytest.fixture(scope="session")
def study(root: Path, geo: Path) -> Study:
    return run(catalog(root), geo, read_protocol())
