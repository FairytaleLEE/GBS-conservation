"""Selection-rule masks for physically motivated graph sparsification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class NodeMetadata:
    material: np.ndarray
    region: np.ndarray
    source: str
    synthetic: bool


@dataclass(frozen=True)
class SelectionResult:
    name: str
    description_ko: str
    physical_meaning_ko: str
    mask: np.ndarray
    metadata_source: str
    synthetic_metadata: bool


def load_or_make_metadata(
    points,
    metadata_csv: Path | None = None,
    synthetic_pattern: str = "quadrant",
) -> NodeMetadata:
    n_nodes = len(points)
    if metadata_csv is not None:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("metadata CSV reading requires pandas.") from exc
        df = pd.read_csv(metadata_csv)
        required = {"node_index", "material", "region"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"metadata CSV missing columns: {sorted(missing)}")
        df = df.sort_values("node_index")
        if len(df) != n_nodes:
            raise ValueError(f"metadata row count {len(df)} does not match node count {n_nodes}")
        expected = np.arange(n_nodes)
        if not np.array_equal(df["node_index"].to_numpy(dtype=int), expected):
            raise ValueError("metadata node_index must be 0..n_modes-1 after ordering.")
        return NodeMetadata(
            material=df["material"].astype(str).to_numpy(),
            region=df["region"].astype(str).to_numpy(),
            source=str(metadata_csv),
            synthetic=False,
        )

    material, region = make_synthetic_metadata(points, synthetic_pattern)
    return NodeMetadata(
        material=material,
        region=region,
        source=f"synthetic_{synthetic_pattern}",
        synthetic=True,
    )


def make_synthetic_metadata(points, pattern: str) -> tuple[np.ndarray, np.ndarray]:
    """Create exploratory labels for selection-rule tests on grid-like point sets."""
    x = points["x"].to_numpy(dtype=float)
    y = points["y"].to_numpy(dtype=float)
    x_rank = _dense_rank(x)
    y_rank = _dense_rank(y)
    n_x = int(x_rank.max() + 1) if x_rank.size else 1
    n_y = int(y_rank.max() + 1) if y_rank.size else 1

    if pattern == "quadrant":
        x0 = float(np.median(x))
        y0 = float(np.median(y))
        material = np.where(x >= x0, "synthetic_material_right", "synthetic_material_left")
        region = np.array(
            [f"synthetic_q{int(xi >= x0)}{int(yi >= y0)}" for xi, yi in zip(x, y, strict=False)],
            dtype=object,
        )
    elif pattern == "checkerboard2":
        material = np.array([f"synthetic_checker_{(xi // 2 + yi // 2) % 2}" for xi, yi in zip(x_rank, y_rank, strict=False)])
        region = material.copy()
    elif pattern == "checkerboard3":
        material = np.array([f"synthetic_checker_{(xi // 3 + yi // 3) % 2}" for xi, yi in zip(x_rank, y_rank, strict=False)])
        region = material.copy()
    elif pattern == "vertical_stripes2":
        material = np.array([f"synthetic_vstripe_{xi // 2}" for xi in x_rank])
        region = material.copy()
    elif pattern == "vertical_stripes3":
        material = np.array([f"synthetic_vstripe_{xi // 3}" for xi in x_rank])
        region = material.copy()
    elif pattern == "horizontal_stripes2":
        material = np.array([f"synthetic_hstripe_{yi // 2}" for yi in y_rank])
        region = material.copy()
    elif pattern == "horizontal_stripes3":
        material = np.array([f"synthetic_hstripe_{yi // 3}" for yi in y_rank])
        region = material.copy()
    elif pattern == "radial2":
        material, region = _radial_labels(x, y, n_bins=2)
    elif pattern == "radial3":
        material, region = _radial_labels(x, y, n_bins=3)
    else:
        known = ", ".join(SYNTHETIC_PATTERNS)
        raise ValueError(f"Unknown synthetic metadata pattern '{pattern}'. Known patterns: {known}")

    return np.asarray(material, dtype=object), np.asarray(region, dtype=object)


def _dense_rank(values: np.ndarray) -> np.ndarray:
    unique = {value: idx for idx, value in enumerate(sorted(np.unique(values)))}
    return np.array([unique[value] for value in values], dtype=int)


def _radial_labels(x: np.ndarray, y: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    radius = np.sqrt((x - float(np.mean(x))) ** 2 + (y - float(np.mean(y))) ** 2)
    if np.max(radius) <= 1e-12:
        bins = np.zeros_like(radius, dtype=int)
    else:
        edges = np.quantile(radius, np.linspace(0.0, 1.0, n_bins + 1))
        edges[-1] += 1e-9
        bins = np.digitize(radius, edges[1:-1], right=False)
    labels = np.array([f"synthetic_radial_{int(value)}" for value in bins], dtype=object)
    return labels, labels.copy()


def _full_mask(n_nodes: int) -> np.ndarray:
    mask = np.ones((n_nodes, n_nodes), dtype=bool)
    np.fill_diagonal(mask, False)
    return mask


def _label_mask(labels: np.ndarray, same: bool) -> np.ndarray:
    labels = np.asarray(labels)
    mask = labels[:, None] == labels[None, :]
    if not same:
        mask = ~mask
    np.fill_diagonal(mask, False)
    return mask


def build_selection(
    name: str,
    adjacency_raw: np.ndarray,
    strain_abs: np.ndarray,
    metadata: NodeMetadata,
    strain_quantile: float = 0.7,
) -> SelectionResult:
    n_nodes = int(adjacency_raw.shape[0])
    if name == "none":
        mask = _full_mask(n_nodes)
        description = "edge selection을 적용하지 않는다."
        meaning = "mapping 자체의 연속 weight 구조를 기준선으로 사용한다."
    elif name == "strain_top_quantile":
        upper = np.abs(strain_abs[np.triu_indices(n_nodes, k=1)])
        nonzero = upper[upper > 0]
        threshold = float(np.quantile(nonzero, strain_quantile)) if nonzero.size else np.inf
        mask = np.abs(strain_abs) >= threshold
        np.fill_diagonal(mask, False)
        description = f"상위 {100 * (1.0 - strain_quantile):.1f}% strain edge만 유지한다."
        meaning = "큰 변형이 발생한 연결을 손상/응력 집중 후보 coupling으로 강조한다."
    elif name == "material_same":
        mask = _label_mask(metadata.material, same=True)
        description = "같은 material label을 가진 node 사이 edge만 유지한다."
        meaning = "동일 물질 내부의 strain-mediated coupling만 GBS graph에 반영한다."
    elif name == "material_interface":
        mask = _label_mask(metadata.material, same=False)
        description = "서로 다른 material label을 가진 node 사이 edge만 유지한다."
        meaning = "물질 경계면 또는 interface coupling을 선택적으로 강조한다."
    elif name == "region_gate":
        mask = _label_mask(metadata.region, same=True)
        description = "같은 region label 내부 edge만 유지한다."
        meaning = "구획 내부의 국소 상관을 먼저 분리해 분석한다."
    else:
        known = "none, strain_top_quantile, material_same, material_interface, region_gate"
        raise ValueError(f"Unknown selection '{name}'. Known selections: {known}")

    mask = np.asarray(mask, dtype=bool)
    mask = np.logical_and(mask, mask.T)
    np.fill_diagonal(mask, False)
    return SelectionResult(
        name=name,
        description_ko=description,
        physical_meaning_ko=meaning,
        mask=mask,
        metadata_source=metadata.source,
        synthetic_metadata=metadata.synthetic,
    )


DEFAULT_SELECTIONS = ("none", "strain_top_quantile")


SYNTHETIC_PATTERNS = (
    "quadrant",
    "checkerboard2",
    "checkerboard3",
    "vertical_stripes2",
    "vertical_stripes3",
    "horizontal_stripes2",
    "horizontal_stripes3",
    "radial2",
    "radial3",
)
