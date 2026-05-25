"""Figure generation for covariance mapping benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _prepare_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _grid_shape(n_items: int, max_cols: int = 5) -> tuple[int, int]:
    cols = min(max_cols, max(n_items, 1))
    rows = int(np.ceil(n_items / cols))
    return rows, cols


def plot_heatmap_grid(items: list[dict[str, object]], key: str, output_path: Path, title: str) -> None:
    plt = _prepare_matplotlib()
    rows, cols = _grid_shape(len(items))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), squeeze=False)
    values = [np.asarray(item[key]) for item in items]
    vmax = max(float(np.max(np.abs(value))) for value in values) if values else 1.0
    vmax = vmax if vmax > 0 else 1.0
    for ax, item, value in zip(axes.ravel(), items, values, strict=False):
        image = ax.imshow(value, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(str(item["case_id"]), fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[len(items) :]:
        ax.axis("off")
    fig.suptitle(title)
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.75)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_selection_masks(items: list[dict[str, object]], output_path: Path) -> None:
    plt = _prepare_matplotlib()
    rows, cols = _grid_shape(len(items))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.8 * rows), squeeze=False)
    for ax, item in zip(axes.ravel(), items, strict=False):
        ax.imshow(np.asarray(item["selection_mask"], dtype=int), cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(str(item["case_id"]), fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[len(items) :]:
        ax.axis("off")
    fig.suptitle("Selection masks")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_spectra(items: list[dict[str, object]], output_path: Path) -> None:
    plt = _prepare_matplotlib()
    fig, ax = plt.subplots(figsize=(9, 5))
    for item in items:
        eigvals = np.linalg.eigvalsh(np.asarray(item["covariance"], dtype=float))
        ax.plot(np.sort(eigvals), linewidth=1.2, alpha=0.85, label=str(item["case_id"]))
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel("Covariance eigenvalue")
    ax.set_title("Covariance spectrum")
    ax.grid(True, alpha=0.25)
    if len(items) <= 12:
        ax.legend(fontsize=7, ncol=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_photon_proxy(items: list[dict[str, object]], output_path: Path) -> None:
    plt = _prepare_matplotlib()
    labels = [str(item["case_id"]) for item in items]
    values = [float(item["covariance_diag"]["mean_photon_proxy_total"]) for item in items]
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(items)), 5))
    ax.bar(np.arange(len(values)), values, color="#4c78a8")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Mean photon number proxy")
    ax.set_title("Photon proxy by mapping and selection")
    ax.grid(axis="y", alpha=0.25)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_metadata_layout(points, material: np.ndarray, region: np.ndarray, output_path: Path) -> None:
    plt = _prepare_matplotlib()
    xy = points[["x", "y"]].to_numpy(dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), squeeze=False)
    for ax, labels, title in [
        (axes[0, 0], np.asarray(material), "Synthetic material"),
        (axes[0, 1], np.asarray(region), "Synthetic region"),
    ]:
        unique = {label: idx for idx, label in enumerate(sorted(set(labels)))}
        colors = np.array([unique[label] for label in labels], dtype=float)
        scatter = ax.scatter(xy[:, 0], xy[:, 1], c=colors, cmap="tab10", s=120, edgecolor="black", linewidth=0.6)
        for idx, (xval, yval) in enumerate(xy):
            ax.text(xval, yval, str(idx), ha="center", va="center", fontsize=7, color="white")
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        handles = [
            plt.Line2D([0], [0], marker="o", color="w", label=str(label), markerfacecolor=scatter.cmap(scatter.norm(color)), markersize=8)
            for label, color in unique.items()
        ]
        ax.legend(handles=handles, fontsize=7, loc="best")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostic_matrices(items: list[dict[str, object]], output_path: Path) -> None:
    plt = _prepare_matplotlib()
    mappings = sorted({str(item["mapping"]) for item in items})
    selections = sorted({str(item["selection"]) for item in items})
    metrics = [
        ("edge_count", "Edges", "graph_diag"),
        ("isolated_nodes", "Isolated nodes", "graph_diag"),
        ("mean_photon_proxy_total", "Photon proxy", "covariance_diag"),
        ("bond_stress_max", "Max bond stress", "covariance_diag"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    for ax, (metric, title, diag_key) in zip(axes.ravel(), metrics, strict=False):
        matrix = np.full((len(mappings), len(selections)), np.nan, dtype=float)
        for item in items:
            row = mappings.index(str(item["mapping"]))
            col = selections.index(str(item["selection"]))
            matrix[row, col] = float(item[diag_key][metric])
        image = ax.imshow(matrix, cmap="viridis")
        ax.set_title(title)
        ax.set_xticks(np.arange(len(selections)))
        ax.set_xticklabels(selections, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(np.arange(len(mappings)))
        ax.set_yticklabels(mappings, fontsize=8)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                if np.isfinite(value):
                    ax.text(j, i, f"{value:.2g}", ha="center", va="center", fontsize=7, color="white")
        fig.colorbar(image, ax=ax, shrink=0.8)
    fig.suptitle("Benchmark diagnostic matrix")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
