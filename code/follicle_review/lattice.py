from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from .counts import Vector
from .protocol import TARGETS
from .visium import Section

OFFSETS = ((0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1))


def bitset(indices: Iterable[int]) -> int:
    value = 0
    for i in indices:
        value |= 1 << int(i)
    return value


def members(mask: int) -> Iterator[int]:
    if mask < 0:
        raise ValueError("Negative membership mask")
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


@dataclass(frozen=True)
class Lattice:
    adjacent: tuple[tuple[int, ...], ...]
    patches: tuple[int, ...]
    raster: tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.adjacent)

    def means(self, values: Vector) -> Vector:
        if values.shape != (self.size,) or not np.isfinite(values).all():
            raise ValueError("A finite score is required at each center")
        out = np.empty(self.size, dtype=np.float64)
        for i, neighbors in enumerate(self.adjacent):
            out[i] = values[[i, *neighbors]].mean()
        return out

    def fractions(self, positive: int) -> Vector:
        return np.fromiter(
            ((patch & positive).bit_count() / patch.bit_count() for patch in self.patches),
            dtype=np.float64,
            count=self.size,
        )


def neighborhoods(section: Section) -> Lattice:
    lookup = {s.grid: i for i, s in enumerate(section.spots)}
    adjacent = []
    patches = []
    for i, spot in enumerate(section.spots):
        neighbors = tuple(
            lookup[key]
            for dy, dx in OFFSETS
            if (key := (spot.row + dy, spot.column + dx)) in lookup
        )
        adjacent.append(neighbors)
        patches.append(bitset((i, *neighbors)))
    raster = tuple(sorted(range(section.size), key=lambda k: section.spots[k].grid))
    return Lattice(tuple(adjacent), tuple(patches), raster)


@dataclass(frozen=True)
class Region:
    label: str
    mask: int

    @property
    def size(self) -> int:
        return self.mask.bit_count()

    def coverage(self, inspected: int) -> int:
        return (inspected & self.mask).bit_count()

    def reached(self, inspected: int) -> bool:
        return self.coverage(inspected) * 2 >= self.size


@dataclass(frozen=True)
class Targets:
    regions: tuple[Region, ...]
    excluded: tuple[Region, ...]
    eligible: int
    annotated: int

    def group(self, label: str) -> tuple[Region, ...]:
        return tuple(r for r in self.regions if r.label == label)

    def report(self, section: Section) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for i, region in enumerate((*self.regions, *self.excluded)):
            spots = [section.spots[j] for j in members(region.mask)]
            rows.append(
                {
                    "section": section.sample.number,
                    "component": i + 1,
                    "label": region.label,
                    "size": region.size,
                    "eligible": i < len(self.regions),
                    "minimum_hits": (region.size + 1) // 2,
                    "centroid_row": sum(s.row for s in spots) / region.size,
                    "centroid_col": sum(s.column for s in spots) / region.size,
                }
            )
        return rows


def components(section: Section, lattice: Lattice, minimum: int) -> Targets:
    if minimum <= 0 or lattice.size != section.size:
        raise ValueError("Invalid component size or grid")
    kept = []
    small = []
    eligible = 0
    annotated = 0
    for label in TARGETS:
        indices = section.indices(label)
        unseen = set(indices)
        for start in indices:
            if start not in unseen:
                continue
            unseen.remove(start)
            frontier = [start]
            mask = 0
            while frontier:
                now = frontier.pop()
                mask |= 1 << now
                for other in lattice.adjacent[now]:
                    if other in unseen:
                        unseen.remove(other)
                        frontier.append(other)
            region = Region(label, mask)
            annotated |= mask
            if region.size >= minimum:
                kept.append(region)
                eligible |= mask
            else:
                small.append(region)
    return Targets(tuple(kept), tuple(small), eligible, annotated)
