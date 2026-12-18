from collections.abc import Callable
from pathlib import Path
from typing import cast

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .inspection import FieldReview
from .lattice import members
from .protocol import IMM, NEG, PANELS, SFL
from .section_totals import macro, outcome_grid
from .statistics import detectable, sign_floor
from .storage import atomic_path
from .study import Study

INK = "#172c44"
BLUE = "#356BA5"
GOLD = "#c28018"
TEAL = "#087e76"
RED = "#c34638"
GREY = "#65778d"
PALETTE = {SFL: RED, IMM: TEAL, NEG: GREY}
LABELS = {
    "lineage": "B lineage",
    "organizer": "Organizer",
    "germinal": "Germinal center",
    "helper": "Follicular helper T",
    "plasma": "Plasma",
    "proliferation": "Proliferation",
    "duo": "Two panels",
    "trio": "Three panels",
    "random": "Random",
    "raster": "Raster",
    "oracle": "Label-informed",
}
METHODS = {
    "lineage": INK,
    "organizer": TEAL,
    "trio": RED,
    "duo": GOLD,
    "raster": BLUE,
    "random": GREY,
    "oracle": "#795591",
    "germinal": "#987868",
}


def names(study: Study) -> list[str]:
    return [f"P-{v.number}" for v in study.reviews]


def panel(ax: Axes, letter: str, title: str) -> None:
    ax.set_title(f"{letter}   {title}", loc="left", color=INK, weight="bold", pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)


def fractions(ax: Axes) -> None:
    ax.set_ylim(0, 1.06)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))


def overview(study: Study, figure: Figure) -> None:
    grid = figure.add_gridspec(2, 2)
    a = figure.add_subplot(grid[0, :])
    b = figure.add_subplot(grid[1, 0])
    c = figure.add_subplot(grid[1, 1])
    panel(a, "A", "Maturity labels across the primary renal series")
    series = study.cohort.all_sections
    ticks = np.arange(len(series))
    lower = [section.labels.count(IMM) for section in series]
    upper = [section.labels.count(SFL) for section in series]
    a.bar(ticks, lower, color=TEAL, label="Immature")
    a.bar(ticks, upper, bottom=lower, color=RED, label="SFL")
    a.set_xticks(ticks, [str(s.sample.number) for s in series])
    a.set_xlabel("Section number")
    a.set_ylabel("Labeled spots")
    a.legend(ncols=2, loc="upper left")
    panel(b, "B", "Screening the second renal series")
    counts = [
        len(study.overlap),
        sum(not row["joint"] for row in study.overlap),
        sum(bool(row["selected"]) for row in study.overlap),
    ]
    bars = b.bar(["All", "After overlap", "Both labels"], counts, color=[GREY, BLUE, INK])
    b.bar_label(bars, padding=3)
    b.set_ylim(0, max(counts) * 1.18)
    b.set_ylabel("Sections")
    panel(c, "C", "Primary prostate B-cell contributions")
    broad = [cast(int, r["broad"]) for r in study.donor_rows]
    both = [cast(int, r["both"]) for r in study.donor_rows]
    donor_names = [cast(int, row["donor_order"]) for row in study.donor_rows]
    bars = c.bar(donor_names, broad, color=BLUE, label="Broad annotation")
    c.bar(donor_names, both, color=INK, label="Both annotations")
    c.bar_label(bars, padding=3)
    c.set_yscale("log")
    c.set_ylim(0.8, max(broad) * 5)
    c.set_xlabel("Donor order")
    c.set_ylabel("Nuclei, log scale")
    c.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncols=2)


def design(study: Study, figure: Figure) -> None:
    a, b, c, d = [figure.add_subplot(2, 2, i) for i in range(1, 5)]
    panel(a, "A", "Spots and eligible region counts")
    panel(b, "B", "RNA depth by label")
    axis = np.arange(len(study.profiles))
    for sign, label, text in [(-1, SFL, "SFL"), (1, IMM, "Immature")]:
        counts = [len(v.scores.section.indices(label)) for v in study.reviews]
        bars = a.bar(axis + sign * 0.18, counts, width=0.36, color=PALETTE[label], label=text)
        a.bar_label(
            bars, labels=[str(len(v.targets.group(label))) for v in study.reviews], padding=3
        )
    a.set_xticks(axis, names(study))
    a.set_ylabel("Spots, with region count above")
    a.set_ylim(0, a.get_ylim()[1] * 1.18)
    a.legend(ncols=2)
    for j, (label, name) in enumerate([(NEG, "Non-TLS"), (IMM, "Immature"), (SFL, "SFL")]):
        values = [p.depths(label) for p in study.profiles]
        q = np.array([np.quantile(x, [0.25, 0.5, 0.75]) for x in values])
        error = np.vstack((q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]))
        b.errorbar(
            axis + (j - 1) * 0.2,
            q[:, 1],
            yerr=error,
            fmt="o",
            color=PALETTE[label],
            label=name,
            capsize=3,
        )
    b.set_xticks(axis, names(study))
    b.set_yscale("log")
    b.set_ylabel("Median UMI and interquartile range")
    b.legend(ncols=3, loc="lower center")
    b.set_ylim(bottom=max(1, b.get_ylim()[0] / 3))
    panel(c, "C", "Two-sided sign-test floor")
    sizes = list(range(2, 12))
    c.plot(sizes, [sign_floor(m) for m in sizes], marker="o", color=INK)
    c.axhline(study.protocol.alpha, color=RED, linestyle="--")
    c.set_yscale("log")
    c.set_xticks(sizes)
    c.set_xlabel("Independent nonzero comparisons")
    c.set_ylabel("Minimum probability")
    panel(d, "D", "Fisher-scale power calculation")
    n = list(range(4, 11))
    r = [detectable(m, study.protocol.alpha, study.protocol.power) for m in n]
    d.plot(n, r, marker="o", color=TEAL)
    d.set_xlabel("Independent observations")
    d.set_ylabel(f"Detectable |r| at {study.protocol.power:.0%} power")


def contrast_plot(study: Study, figure: Figure) -> None:
    a, b, c, d = [figure.add_subplot(2, 2, i) for i in range(1, 5)]
    a.set_title("A   Within-section AUROC", loc="left", weight="bold", pad=14)
    matrix = np.array([[p.contrasts[key].auc for p in study.profiles] for key in PANELS])
    a.imshow(matrix, vmin=0, vmax=1, cmap="RdBu_r", aspect="auto")
    xs = np.arange(len(study.profiles))
    a.set_xticks(xs, names(study))
    a.set_yticks(range(len(PANELS)), [LABELS[k] for k in PANELS])
    for (i, j), value in np.ndenumerate(matrix):
        color = "white" if abs(value - 0.5) > 0.29 else INK
        a.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, weight="bold")
    panel(b, "B", "Common support")
    b.bar(xs, [len(p.matching.graph.sfl) for p in study.profiles], color="#dce6ee", label="SFL")
    b.bar(xs, [p.matching.bound.pairs for p in study.profiles], color=INK, label="Matched")
    b.scatter(
        xs,
        [p.matching.bound.ceiling for p in study.profiles],
        marker="_",
        s=320,
        linewidth=3,
        color=RED,
        label="Ceiling",
    )
    b.set_xticks(xs, names(study))
    b.set_ylabel("Spots")
    b.legend(ncols=3, loc="upper center")
    b.set_ylim(top=b.get_ylim()[1] * 1.22)
    for ax, key, letter in [(c, "lineage", "C"), (d, "organizer", "D")]:
        panel(ax, letter, LABELS[key])
        ax.axhline(0, linewidth=0.8, color=GREY)
        for j, profile in enumerate(study.profiles):
            result = profile.contrasts[key]
            before = result.full.smd
            after = result.matched.smd if result.matched else None
            if before is not None and after is not None:
                ax.plot([j, j], [before, after], color=GREY, zorder=1)
            if before is not None:
                ax.scatter(j, before, facecolor="white", edgecolor=INK, s=60, zorder=2)
            if after is None:
                ax.text(j, 0.07, "NE", ha="center", color=RED)
            else:
                ax.scatter(j, after, color=TEAL, s=60, zorder=3)
        ax.set_xticks(xs, names(study))
        ax.set_ylabel("Standardized difference")
        ax.set_xlabel("Open circle, full groups     •     Filled circle, matched groups")
        ax.set_xlim(-0.5, len(xs) - 0.5)


def spatial(ax: Axes, field: FieldReview, percentage: int) -> None:
    section = field.scores.section
    coordinates = np.array([(s.column, s.row * np.sqrt(3)) for s in section.spots])
    ax.scatter(coordinates[:, 0], coordinates[:, 1], s=4, color="#d4dfe7", linewidths=0)
    for label, name in [(IMM, "Immature"), (SFL, "SFL")]:
        pts = coordinates[list(section.indices(label))]
        ax.scatter(pts[:, 0], pts[:, 1], s=14, color=PALETTE[label], label=name, linewidths=0)
    visited = coordinates[list(members(field.selections["lineage", percentage].mask))]
    ax.scatter(
        visited[:, 0],
        visited[:, 1],
        s=18,
        edgecolor=INK,
        facecolor="none",
        linewidths=0.55,
        label="Reviewed",
    )
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, 0.02), markerscale=1.6)


def review_plot(study: Study, figure: Figure) -> None:
    a, b, c, d = [figure.add_subplot(2, 2, i) for i in range(1, 5)]
    groups = outcome_grid(study.reviews, study.protocol)
    p = study.protocol.primary
    budgets = study.protocol.percentages
    panel(a, "A", "Mean region recall across sections")
    for method, color in METHODS.items():
        y = [macro(groups[method, pct], "region_recall") for pct in budgets]
        a.plot(
            budgets,
            np.asarray(y, dtype=float),
            color=color,
            label=LABELS[method],
            marker="o",
            linewidth=1.8,
        )
    a.set_xticks(budgets, [f"{pct}%" for pct in budgets])
    fractions(a)
    a.set_xlabel("Tissue budget")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=3, fontsize=8)
    panel(b, "B", f"Region recall at {p}%")
    xs = np.arange(len(study.reviews))
    for i, key in enumerate(["lineage", "trio", "raster", "random"]):
        bars = [row.value("region_recall") for row in groups[key, p]]
        b.bar(xs + (i - 1.5) * 0.19, bars, width=0.18, label=LABELS[key], color=METHODS[key])
    fractions(b)
    b.set_xticks(xs, names(study))
    b.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    section = next(v for v in study.reviews if v.number == 8)
    panel(c, "C", f"P-{section.number}   B-lineage review")
    spatial(c, section, p)
    panel(d, "D", "B-lineage recall by maturity")
    for offset, key, label, color in [
        (-0.18, "sfl_recall", "SFL", RED),
        (0.18, "immature_recall", "Immature", TEAL),
    ]:
        recalls = [row.value(key) for row in groups["lineage", p]]
        d.bar(xs + offset, recalls, width=0.35, label=label, color=color)
    fractions(d)
    d.set_xticks(xs, names(study))
    d.legend(ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))


def draw(study: Study, output: Path) -> None:
    charts: dict[str, Callable[[Study, Figure], None]] = {
        "cohorts": overview,
        "design": design,
        "contrasts": contrast_plot,
        "review": review_plot,
    }
    theme = {
        "figure.constrained_layout.hspace": 0.11,
        "figure.constrained_layout.wspace": 0.06,
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GREY,
        "legend.frameon": False,
        "axes.titlecolor": INK,
    }
    with mpl.rc_context(theme):
        for name, render in charts.items():
            canvas = Figure(figsize=(12, 9.4), layout="constrained")
            render(study, canvas)
            with atomic_path(output / f"{name}.png") as path:
                canvas.savefig(path, dpi=150, metadata={"Software": None})
            canvas.clear()
