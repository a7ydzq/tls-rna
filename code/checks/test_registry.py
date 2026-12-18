import gzip
from pathlib import Path

import pytest

from follicle_review import read_protocol
from follicle_review.catalogue_audit import metadata_paths
from follicle_review.sources import (
    BINARY,
    MATURITY,
    NUCLEI,
    SPATIAL,
    acquire,
    catalog,
)
from follicle_review.study import Study


def test_registry_consistency_with_accessions(root: Path) -> None:
    registry = catalog(root)
    assert len(registry.cohort(MATURITY)) == 19
    assert len(registry.cohort(BINARY)) == 24
    assert len(registry.cohort(SPATIAL)) == 17
    assert len(registry.cohort(NUCLEI)) == 1
    names = {asset.name for asset in registry.required()}
    assert set(registry.links) == names
    locations = metadata_paths(registry, root)
    assert len(locations) == 14
    assert len(set(locations.values())) == len(locations)
    for name, url in registry.links.items():
        key = name.split("_")[0]
        assert url.split("/")[-3:] == [key, "suppl", name]
        assert url.split("/")[-4] == key[:-3] + "nnn"
    assert {item.number for item in registry.cohort(SPATIAL)} == set(range(1, 18))
    with pytest.raises(ValueError):
        registry.cohort("unregistered")


def test_source_and_sample_digest_validation(geo: Path, root: Path, study: Study) -> None:
    registry = catalog(root)
    report = study.inputs
    names = [row["name"] for row in report["paired_and_spatial"]["members"]]
    assert len(set(names)) == 49
    assert sum((geo / name).stat().st_size for name in names) == 57859519
    for name in names:
        if name.endswith(".gz"):
            with gzip.open(geo / name, "rb") as source:
                content = source.read()
            assert len(content) > 0
        else:
            with (geo / name).open("rb") as source:
                assert source.read(8) == b"\x89HDF\r\n\x1a\n"
    assert acquire(registry, geo, 3, SPATIAL) == {"present": 34, "retrieved": 0}
    with pytest.raises(ValueError):
        acquire(registry, geo, 0)


def test_configuration_is_explicit() -> None:
    protocol = read_protocol()
    assert protocol.seed == 20261216
    assert protocol.permutations == 500
    assert protocol.primary == 10 and protocol.percentages == (5, 10, 20)
    assert protocol.minimum_region == 3 and protocol.caliper == 0.2
    assert protocol.factor == 10000
    assert protocol.alpha == 0.05 and protocol.power == 0.8
    assert len(protocol.genes) == 42
    assert set(protocol.panels["proliferation"]) & set(protocol.panels["germinal"]) == {"MKI67"}
    assert protocol.defaults.variance == "degrees_of_freedom"
    assert read_protocol() == protocol
