from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

SFL = "TLS_SFL"
IMM = "TLS_immature"
NEG = "NO_TLS"
POS = "TLS"
TARGETS = (SFL, IMM)
PANELS = ("lineage", "organizer", "germinal", "helper", "plasma", "proliferation")
COMBINATIONS = {"duo": PANELS[:2], "trio": PANELS[:3]}
ORDERS = (*PANELS, *COMBINATIONS, "raster", "random", "oracle")


@dataclass(frozen=True)
class Defaults:
    interval_level: float
    random_budget_order: str
    variance: str
    block_columns: int
    broad: str
    specific: str

    def __post_init__(self) -> None:
        if self.random_budget_order not in ("shared", "sequential"):
            raise ValueError("Unknown permutation coupling")
        if self.variance not in ("equal", "degrees_of_freedom"):
            raise ValueError("Unknown variance pooling")
        if not 0 < self.interval_level < 1 or self.block_columns < 1:
            raise ValueError("Invalid confidence level or read block")
        if not self.specific or not self.broad or self.specific == self.broad:
            raise ValueError("Two distinct annotation fields required")


@dataclass(frozen=True)
class Protocol:
    factor: int
    caliper: float
    minimum_region: int
    percentages: tuple[int, ...]
    primary: int
    permutations: int
    seed: int
    alpha: float
    power: float
    panels: dict[str, tuple[str, ...]]
    defaults: Defaults

    def __post_init__(self) -> None:
        if tuple(self.panels) != PANELS:
            raise ValueError("Unexpected RNA panel names or order")
        for name, genes in self.panels.items():
            if not genes or len(set(genes)) != len(genes) or any(not g for g in genes):
                raise ValueError(f"Invalid members for {name}")
        if sorted(set(self.percentages)) != list(self.percentages):
            raise ValueError("Budgets must be distinct and increasing")
        if self.primary not in self.percentages or not all(
            0 < pct <= 100 for pct in self.percentages
        ):
            raise ValueError("Invalid primary budget or percentages")
        if not 0 < self.alpha < self.power < 1:
            raise ValueError("Invalid design probabilities")
        if self.permutations < 1 or self.seed < 0:
            raise ValueError("Invalid permutation schedule")
        if self.minimum_region < 1 or self.factor < 1 or not 0 <= self.caliper < float("inf"):
            raise ValueError("Invalid region, library or distance settings")

    @property
    def genes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(gene for group in self.panels.values() for gene in group))

    def budgets(self, tissue: int) -> dict[int, int]:
        if tissue < 1:
            raise ValueError("Empty tissue")
        return {p: tissue * p // 100 for p in self.percentages}


def settings(filename: str, overrides: tuple[str, ...]) -> dict[str, Any]:
    base = OmegaConf.load(Path(__file__).with_name(filename))
    OmegaConf.set_struct(base, True)
    merged = OmegaConf.merge(base, OmegaConf.from_dotlist(list(overrides)))
    result = OmegaConf.to_container(merged, resolve=False, throw_on_missing=True)
    if not isinstance(result, dict):
        raise ValueError("Expected named settings")
    return {str(key): value for key, value in result.items()}


def read_protocol(overrides: tuple[str, ...] = ()) -> Protocol:
    tree = settings("sections.yaml", overrides)
    fields = tree["paper"]
    fields["percentages"] = tuple(fields["percentages"])
    fields["panels"] = {name: tuple(genes) for name, genes in fields["panels"].items()}
    return Protocol(**fields, defaults=Defaults(**tree["engineering_defaults"]))
