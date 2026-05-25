"""Aggregate visual comparison across synthetic metadata patterns."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np


def _prepare_matplotlib():
    mpl_config = Path("new/.mplconfig")
    mpl_config.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_config.resolve()))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _read_summary(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _pattern_from_run_dir(path: Path) -> str:
    name = path.name
    prefix = "point1_"
    suffix = "_comparison"
    if name.startswith(prefix) and name.endswith(suffix):
        return name[len(prefix) : -len(suffix)]
    return name


def plot_cross_pattern_metrics(run_dirs: list[Path], output_dir: Path) -> None:
    plt = _prepare_matplotlib()
    rows = []
    for run_dir in run_dirs:
        pattern = _pattern_from_run_dir(run_dir)
        for row in _read_summary(run_dir / "benchmark_summary.csv"):
            row = dict(row)
            row["pattern"] = pattern
            rows.append(row)

    selections = ["material_same", "material_interface", "region_gate"]
    mappings = sorted({row["mapping"] for row in rows})
    patterns = [_pattern_from_run_dir(path) for path in run_dirs]
    metrics = [
        ("edge_count", "Edge count"),
        ("isolated_nodes", "Isolated nodes"),
        ("bond_stress_max", "Max bond stress"),
        ("covariance_condition_proxy", "Covariance condition proxy"),
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    for selection in selections:
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), squeeze=False)
        for ax, (metric, title) in zip(axes.ravel(), metrics, strict=False):
            matrix = np.full((len(patterns), len(mappings)), np.nan, dtype=float)
            for row in rows:
                if row["selection"] != selection:
                    continue
                i = patterns.index(row["pattern"])
                j = mappings.index(row["mapping"])
                matrix[i, j] = float(row[metric])
            image = ax.imshow(matrix, cmap="magma")
            ax.set_title(title)
            ax.set_xticks(np.arange(len(mappings)))
            ax.set_xticklabels(mappings, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(np.arange(len(patterns)))
            ax.set_yticklabels(patterns, fontsize=8)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    value = matrix[i, j]
                    if np.isfinite(value):
                        ax.text(j, i, f"{value:.2g}", ha="center", va="center", fontsize=7, color="white")
            fig.colorbar(image, ax=ax, shrink=0.8)
        fig.suptitle(f"Cross-pattern comparison: {selection}")
        fig.savefig(output_dir / f"cross_pattern_{selection}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot cross-pattern covariance benchmark summaries.")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results/covariance-benchmarks/pattern_comparison_figures"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_cross_pattern_metrics(args.run_dirs, args.output_dir)
    print(f"saved cross-pattern figures: {args.output_dir}")


if __name__ == "__main__":
    main()
