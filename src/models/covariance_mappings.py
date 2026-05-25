"""Covariance mapping strategies from physical strain graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


MappingFn = Callable[["MappingContext"], np.ndarray]


@dataclass(frozen=True)
class MappingContext:
    """Input state shared by all graph-to-covariance mappings."""

    points_before: object
    points_after: object
    strain_dict: dict[tuple[int, int], float]

    @property
    def n_modes(self) -> int:
        return int(len(self.points_before))


@dataclass(frozen=True)
class MappingResult:
    name: str
    description_ko: str
    physical_meaning_ko: str
    adjacency_raw: np.ndarray


def strain_matrix(context: MappingContext, signed: bool = True) -> np.ndarray:
    matrix = np.zeros((context.n_modes, context.n_modes), dtype=float)
    for (i, j), value in context.strain_dict.items():
        matrix[int(i), int(j)] = float(value if signed else abs(value))
    matrix = 0.5 * (matrix + matrix.T)
    np.fill_diagonal(matrix, 0.0)
    return matrix


def sanitize_adjacency(adjacency: np.ndarray) -> np.ndarray:
    clean = np.asarray(adjacency, dtype=float)
    clean = np.nan_to_num(0.5 * (clean + clean.T))
    np.fill_diagonal(clean, 0.0)
    return clean


def spectral_rescale(adjacency: np.ndarray, alpha: float) -> np.ndarray:
    clean = sanitize_adjacency(adjacency)
    if clean.size == 0:
        return clean
    try:
        radius = float(np.max(np.abs(np.linalg.eigvalsh(clean))))
    except np.linalg.LinAlgError:
        radius = float(np.max(np.linalg.svd(clean, compute_uv=False)))
    if radius > 1e-12:
        clean = clean * (float(alpha) / radius)
    return sanitize_adjacency(clean)


def degree_normalize(adjacency: np.ndarray) -> np.ndarray:
    clean = sanitize_adjacency(adjacency)
    degree = np.sum(np.abs(clean), axis=1)
    inv_sqrt = np.zeros_like(degree)
    np.divide(1.0, np.sqrt(degree), out=inv_sqrt, where=degree > 1e-12)
    normalized = clean * inv_sqrt[:, None] * inv_sqrt[None, :]
    normalized[degree <= 1e-12, :] = 0.0
    normalized[:, degree <= 1e-12] = 0.0
    return sanitize_adjacency(normalized)


def finalize_adjacency(adjacency: np.ndarray, alpha: float, normalize: bool = False) -> np.ndarray:
    clean = degree_normalize(adjacency) if normalize else sanitize_adjacency(adjacency)
    return spectral_rescale(clean, alpha=alpha)


def _strain_abs(context: MappingContext) -> MappingResult:
    return MappingResult(
        name="strain_abs",
        description_ko="strain 크기의 절댓값을 edge weight로 사용하는 기본 매핑",
        physical_meaning_ko="변형이 큰 연결을 강한 pairwise coupling으로 해석한다.",
        adjacency_raw=np.abs(strain_matrix(context, signed=True)),
    )


def _signed_split(context: MappingContext) -> MappingResult:
    return MappingResult(
        name="signed_split",
        description_ko="인장/압축 strain의 부호를 보존하는 매핑",
        physical_meaning_ko="인장과 압축을 같은 크기의 coupling이 아니라 서로 다른 phase/sign 구조로 구분한다.",
        adjacency_raw=strain_matrix(context, signed=True),
    )


def _geometry_weighted(context: MappingContext) -> MappingResult:
    points = context.points_before[["x", "y"]].to_numpy(dtype=float)
    base = np.abs(strain_matrix(context, signed=True))
    distances = np.zeros_like(base)
    nonzero_distances = []
    for i in range(context.n_modes):
        for j in range(i + 1, context.n_modes):
            if base[i, j] == 0:
                continue
            dist = float(np.linalg.norm(points[i] - points[j]))
            distances[i, j] = dist
            distances[j, i] = dist
            nonzero_distances.append(dist)
    sigma = float(np.median(nonzero_distances)) if nonzero_distances else 1.0
    if sigma <= 1e-12:
        sigma = 1.0
    weights = np.exp(-(distances**2) / (2.0 * sigma**2))
    weights[base == 0] = 0.0
    return MappingResult(
        name="geometry_weighted",
        description_ko="strain weight에 edge 길이 기반 Gaussian distance decay를 곱한 매핑",
        physical_meaning_ko="같은 변형량이라도 공간적으로 가까운 상호작용을 더 강하게 본다.",
        adjacency_raw=base * weights,
    )


def _spectral_filtered(context: MappingContext) -> MappingResult:
    base = np.abs(strain_matrix(context, signed=True))
    if base.size and np.count_nonzero(base) > 0:
        eigvals, eigvecs = np.linalg.eigh(base)
        idx = int(np.argmax(np.abs(eigvals)))
        filtered = base - eigvals[idx] * np.outer(eigvecs[:, idx], eigvecs[:, idx])
        filtered = sanitize_adjacency(filtered)
        filtered[filtered < 0.0] = 0.0
    else:
        filtered = base
    return MappingResult(
        name="spectral_filtered",
        description_ko="dominant common mode를 제거한 뒤 남은 strain 구조를 사용하는 매핑",
        physical_meaning_ko="전체적인 균일 변형보다 국소적/상대적 구조를 강조한다.",
        adjacency_raw=filtered,
    )


def _degree_normalized(context: MappingContext) -> MappingResult:
    base = np.abs(strain_matrix(context, signed=True))
    return MappingResult(
        name="degree_normalized",
        description_ko="degree bias를 줄인 normalized physical graph 매핑",
        physical_meaning_ko="연결 수가 많은 node가 자동으로 지배적이 되는 효과를 줄인다.",
        adjacency_raw=base,
    )


MAPPING_REGISTRY: dict[str, MappingFn] = {
    "strain_abs": _strain_abs,
    "signed_split": _signed_split,
    "geometry_weighted": _geometry_weighted,
    "spectral_filtered": _spectral_filtered,
    "degree_normalized": _degree_normalized,
}


DEFAULT_MAPPINGS = tuple(MAPPING_REGISTRY.keys())


def build_mapping(name: str, context: MappingContext) -> MappingResult:
    if name not in MAPPING_REGISTRY:
        known = ", ".join(sorted(MAPPING_REGISTRY))
        raise ValueError(f"Unknown mapping '{name}'. Known mappings: {known}")
    result = MAPPING_REGISTRY[name](context)
    return MappingResult(
        name=result.name,
        description_ko=result.description_ko,
        physical_meaning_ko=result.physical_meaning_ko,
        adjacency_raw=sanitize_adjacency(result.adjacency_raw),
    )
