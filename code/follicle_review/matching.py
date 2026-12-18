from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from .counts import Index, Scores, Vector
from .protocol import IMM, SFL
from .statistics import standardize


class Edge(NamedTuple):
    distance: float
    sfl: int
    immature: int


@dataclass(frozen=True)
class Graph:
    sfl: tuple[int, ...]
    immature: tuple[int, ...]
    edges: tuple[Edge, ...]

    def __post_init__(self) -> None:
        indices = (*self.sfl, *self.immature)
        if (
            not self.sfl
            or not self.immature
            or min(indices) < 0
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Matching requires disjoint nonempty groups")
        if tuple(sorted(self.edges)) != self.edges:
            raise ValueError("Edge order must respect distance and label order")
        seen = set()
        for distance, i, j in self.edges:
            if not 0 <= distance < float("inf"):
                raise ValueError("Invalid edge length")
            if not 0 <= i < len(self.sfl) or not 0 <= j < len(self.immature):
                raise ValueError("Edge endpoint out of range")
            if (i, j) in seen:
                raise ValueError("Repeated edge")
            seen.add((i, j))

    def index_pairs(self, edges: tuple[Edge, ...]) -> tuple[Index, Index]:
        return (
            np.array([self.sfl[e.sfl] for e in edges], dtype=np.int64),
            np.array([self.immature[e.immature] for e in edges], dtype=np.int64),
        )


@dataclass(frozen=True)
class Certificate:
    eligible_edges: int
    sfl_with_neighbor: int
    immature_with_neighbor: int
    pairs: int
    ceiling: int
    unavoidable_unmatched: int
    retained: float
    mean_distance: float | None
    max_distance: float | None


@dataclass(frozen=True)
class Matching:
    graph: Graph
    accepted: tuple[Edge, ...]
    bound: Certificate

    @property
    def paired_indices(self) -> tuple[Index, Index]:
        return self.graph.index_pairs(self.accepted)

    def distances(self, scores: Scores) -> list[dict[str, object]]:
        left, right = self.paired_indices
        lineage = scores.values["lineage"]
        depth = scores.log_depth
        organizer = scores.values["organizer"]
        rows: list[dict[str, object]] = []
        for k, edge in enumerate(self.accepted):
            i = int(left[k])
            j = int(right[k])
            rows.append(
                {
                    "section": scores.section.sample.number,
                    "pair": k + 1,
                    "sfl_column": i,
                    "immature_column": j,
                    "distance": edge.distance,
                    "delta_lineage": float(lineage[i] - lineage[j]),
                    "delta_log_depth": float(depth[i] - depth[j]),
                    "delta_organizer": float(organizer[i] - organizer[j]),
                }
            )
        return rows


def eligible(
    lineage: Vector,
    depth: Vector,
    sfl: tuple[int, ...],
    immature: tuple[int, ...],
    caliper: float,
) -> Graph:
    if not 0 <= caliper < float("inf") or lineage.shape != depth.shape:
        raise ValueError("Invalid distance inputs")
    indices = np.asarray(sfl + immature, dtype=np.int64)
    if not len(indices) or indices.min() < 0 or indices.max() >= lineage.size:
        raise ValueError("Invalid group indices")
    b = standardize(lineage[indices])
    d = standardize(depth[indices])
    boundary = len(sfl)
    candidates: list[Edge] = []
    for i in range(boundary):
        distance = np.hypot(b[i] - b[boundary:], d[i] - d[boundary:])
        for j in np.flatnonzero(distance <= caliper):
            candidates.append(Edge(float(distance[j]), i, int(j)))
    return Graph(sfl, immature, tuple(sorted(candidates)))


def greedy(graph: Graph) -> tuple[Edge, ...]:
    left: set[int] = set()
    right: set[int] = set()
    chosen = []
    for edge in graph.edges:
        if edge.sfl in left or edge.immature in right:
            continue
        left.add(edge.sfl)
        right.add(edge.immature)
        chosen.append(edge)
    return tuple(chosen)


def certificate(graph: Graph, accepted: tuple[Edge, ...]) -> Certificate:
    left = {e.sfl for e in accepted}
    right = {e.immature for e in accepted}
    count = len(accepted)
    if len(left) != count or len(right) != count:
        raise ValueError("Reused matching endpoint")
    if not set(accepted).issubset(graph.edges):
        raise ValueError("Ineligible pair")
    if any(e.sfl not in left and e.immature not in right for e in graph.edges):
        raise ValueError("Uncovered eligible edge")
    ceiling = min(len(graph.sfl), len(graph.immature), 2 * count)
    distances = [e.distance for e in accepted]
    return Certificate(
        len(graph.edges),
        len({e.sfl for e in graph.edges}),
        len({e.immature for e in graph.edges}),
        count,
        ceiling,
        len(graph.sfl) - ceiling,
        count / len(graph.sfl),
        sum(distances) / count if count else None,
        max(distances, default=None),
    )


def check_maximum(graph: Graph, bounds: Certificate) -> int:
    rows = [edge.sfl for edge in graph.edges]
    cols = [edge.immature for edge in graph.edges]
    array = csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(graph.sfl), len(graph.immature))
    )
    assignment = maximum_bipartite_matching(array, perm_type="column")
    size = int(np.count_nonzero(assignment >= 0))
    if not bounds.pairs <= size <= bounds.ceiling:
        raise ArithmeticError("Maximum matching violates the section bound")
    return size


def match(scores: Scores, caliper: float) -> Matching:
    section = scores.section
    graph = eligible(
        scores.values["lineage"],
        scores.log_depth,
        section.indices(SFL),
        section.indices(IMM),
        caliper,
    )
    accepted = greedy(graph)
    return Matching(graph, accepted, certificate(graph, accepted))
