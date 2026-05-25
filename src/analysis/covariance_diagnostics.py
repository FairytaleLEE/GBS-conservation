"""Diagnostics for graph-to-covariance benchmark runs."""

from __future__ import annotations

import numpy as np


def connected_components(adjacency: np.ndarray, tol: float = 1e-12) -> int:
    graph = np.abs(adjacency) > tol
    n_nodes = graph.shape[0]
    seen = np.zeros(n_nodes, dtype=bool)
    count = 0
    for start in range(n_nodes):
        if seen[start]:
            continue
        count += 1
        stack = [start]
        seen[start] = True
        while stack:
            node = stack.pop()
            neighbors = np.flatnonzero(graph[node] & ~seen)
            seen[neighbors] = True
            stack.extend(int(x) for x in neighbors)
    return count


def graph_diagnostics(adjacency: np.ndarray, tol: float = 1e-12) -> dict[str, float | int | bool]:
    adjacency = np.asarray(adjacency, dtype=float)
    n_nodes = int(adjacency.shape[0])
    upper = np.triu(np.abs(adjacency) > tol, k=1)
    edge_count = int(np.count_nonzero(upper))
    possible_edges = max(n_nodes * (n_nodes - 1) // 2, 1)
    degree = np.sum(np.abs(adjacency), axis=1)
    binary_degree = np.sum(np.abs(adjacency) > tol, axis=1)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (adjacency + adjacency.T))
    idx = int(np.argmax(np.abs(eigvals))) if eigvals.size else 0
    dominant = eigvecs[:, idx] if eigvecs.size else np.zeros(n_nodes)
    denom = float(np.sum(dominant**2) ** 2)
    ipr = float(np.sum(dominant**4) / denom) if denom > 0 else 0.0
    return {
        "n_nodes": n_nodes,
        "edge_count": edge_count,
        "sparsity": float(1.0 - edge_count / possible_edges),
        "degree_mean": float(np.mean(degree)) if degree.size else 0.0,
        "degree_std": float(np.std(degree)) if degree.size else 0.0,
        "degree_max": float(np.max(degree)) if degree.size else 0.0,
        "binary_degree_min": int(np.min(binary_degree)) if binary_degree.size else 0,
        "binary_degree_max": int(np.max(binary_degree)) if binary_degree.size else 0,
        "isolated_nodes": int(np.count_nonzero(binary_degree == 0)),
        "connected_components": connected_components(adjacency, tol=tol),
        "spectral_radius": float(np.max(np.abs(eigvals))) if eigvals.size else 0.0,
        "dominant_eigenvector_ipr": ipr,
        "adjacency_symmetric": bool(np.allclose(adjacency, adjacency.T, atol=1e-9)),
        "adjacency_diagonal_abs_max": float(np.max(np.abs(np.diag(adjacency)))) if n_nodes else 0.0,
    }


def covariance_diagnostics(
    covariance: np.ndarray,
    squeezing_r: np.ndarray,
    cutoff: int,
) -> dict[str, float | int | bool | str]:
    covariance = np.asarray(np.real_if_close(covariance), dtype=float)
    squeezing_r = np.asarray(squeezing_r, dtype=float)
    eigvals = np.linalg.eigvalsh(0.5 * (covariance + covariance.T))
    abs_eigs = np.abs(eigvals)
    positive = abs_eigs[abs_eigs > 1e-12]
    condition = float(np.max(positive) / np.min(positive)) if positive.size else 0.0
    mode_photon = np.sinh(squeezing_r) ** 2
    mean_total = float(np.sum(mode_photon))
    max_mode = float(np.max(mode_photon)) if mode_photon.size else 0.0
    saturation_ratio = max_mode / max(float(cutoff - 1), 1.0)
    if saturation_ratio >= 0.5:
        risk = "high"
    elif saturation_ratio >= 0.2:
        risk = "medium"
    else:
        risk = "low"
    return {
        "covariance_rows": int(covariance.shape[0]),
        "covariance_cols": int(covariance.shape[1]),
        "covariance_finite": bool(np.isfinite(covariance).all()),
        "covariance_symmetric": bool(np.allclose(covariance, covariance.T, atol=1e-8)),
        "covariance_symmetry_error": float(np.max(np.abs(covariance - covariance.T))),
        "covariance_eig_min": float(np.min(eigvals)) if eigvals.size else 0.0,
        "covariance_eig_max": float(np.max(eigvals)) if eigvals.size else 0.0,
        "covariance_condition_proxy": condition,
        "squeezing_abs_max": float(np.max(np.abs(squeezing_r))) if squeezing_r.size else 0.0,
        "mean_photon_proxy_total": mean_total,
        "mean_photon_proxy_max_mode": max_mode,
        "cutoff": int(cutoff),
        "cutoff_saturation_ratio_proxy": float(saturation_ratio),
        "cutoff_saturation_risk": risk,
    }


def covariance_bond_stress(covariance: np.ndarray) -> dict[str, float]:
    n_modes = covariance.shape[0] // 2
    if n_modes <= 1:
        return {"bond_stress_min": 0.0, "bond_stress_max": 0.0, "bond_stress_mean": 0.0}
    stress = []
    for k in range(1, n_modes):
        left = slice(0, 2 * k)
        right = slice(2 * k, 2 * n_modes)
        stress.append(float(np.linalg.norm(covariance[left, right], ord="fro")))
    arr = np.asarray(stress, dtype=float)
    return {
        "bond_stress_min": float(np.min(arr)),
        "bond_stress_max": float(np.max(arr)),
        "bond_stress_mean": float(np.mean(arr)),
    }


def k_subgraph_statistics(adjacency: np.ndarray) -> dict[str, float]:
    weights = np.abs(np.asarray(adjacency, dtype=float))
    weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
    binary = weights > 1e-12
    degree = np.sum(weights, axis=1)
    binary_degree = np.sum(binary, axis=1)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        weights2 = weights @ weights
        triangle_weight = float(np.trace(weights2 @ weights) / 6.0)
        path2_weight = float(np.sum(weights2 * (1.0 - np.eye(weights.shape[0]))) / 2.0)
    triangle_weight = float(np.nan_to_num(triangle_weight, nan=0.0, posinf=0.0, neginf=0.0))
    path2_weight = float(np.nan_to_num(path2_weight, nan=0.0, posinf=0.0, neginf=0.0))
    star3_binary = float(np.sum(binary_degree * (binary_degree - 1) * (binary_degree - 2) / 6.0))
    top3_dense = 0.0
    n_nodes = weights.shape[0]
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            for k in range(j + 1, n_nodes):
                score = float(weights[i, j] + weights[i, k] + weights[j, k])
                if score > top3_dense:
                    top3_dense = score
    return {
        "weighted_triangle_sum": triangle_weight,
        "weighted_two_path_sum": path2_weight,
        "binary_star3_count": star3_binary,
        "top3_dense_subgraph_weight": top3_dense,
    }
