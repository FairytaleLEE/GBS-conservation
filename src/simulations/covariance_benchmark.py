"""Run covariance mapping benchmarks without launching large MPS simulations."""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from new.gbs_covariance import (
    DEFAULT_EXCEL_PATH,
    adjacency_to_gbs_qgate,
    compute_edge_strain,
    load_points_and_lines_from_excel,
    make_ordering_mask_iloc,
    qgate_to_covariance,
    reorder_points_iloc,
)
from src.analysis.covariance_diagnostics import (
    covariance_bond_stress,
    covariance_diagnostics,
    graph_diagnostics,
    k_subgraph_statistics,
)
from src.models.covariance_mappings import (
    DEFAULT_MAPPINGS,
    MappingContext,
    build_mapping,
    finalize_adjacency,
    strain_matrix,
)
from src.models.selection_rules import (
    DEFAULT_SELECTIONS,
    SYNTHETIC_PATTERNS,
    build_selection,
    load_or_make_metadata,
)
from src.plotting.benchmark_figures import (
    plot_diagnostic_matrices,
    plot_heatmap_grid,
    plot_metadata_layout,
    plot_photon_proxy,
    plot_selection_masks,
    plot_spectra,
)


def _split_csv(value: str | None, default: tuple[str, ...]) -> list[str]:
    if not value:
        return list(default)
    return [part.strip() for part in value.split(",") if part.strip()]


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_metadata_csv(path: Path, points, metadata) -> None:
    rows = []
    for idx, row in points.iterrows():
        rows.append(
            {
                "node_index": int(row["node_index"]),
                "x": float(row["x"]),
                "y": float(row["y"]),
                "material": str(metadata.material[idx]),
                "region": str(metadata.region[idx]),
                "metadata_source": metadata.source,
                "synthetic_metadata": bool(metadata.synthetic),
            }
        )
    _write_csv(path, rows)


def _sheet_names(args: argparse.Namespace) -> tuple[str, str]:
    if args.before_sheet and args.after_sheet:
        return args.before_sheet, args.after_sheet
    point_type = int(args.point_type)
    return f"POINT TYPE {point_type}", f"POINT TYPE {point_type + 1}"


def _case_id(mapping_name: str, selection_name: str) -> str:
    return f"{mapping_name}__{selection_name}"


def _load_context(args: argparse.Namespace) -> tuple[MappingContext, np.ndarray, object]:
    before_sheet, after_sheet = _sheet_names(args)
    points_before_raw, lines_before = load_points_and_lines_from_excel(args.excel_path, before_sheet)
    points_after_raw, _ = load_points_and_lines_from_excel(args.excel_path, after_sheet)
    mask = make_ordering_mask_iloc(points_before_raw, args.ordering)
    points_before = reorder_points_iloc(points_before_raw, mask)
    points_after = reorder_points_iloc(points_after_raw, mask)
    strain_dict = compute_edge_strain(points_before, points_after, lines_before)
    context = MappingContext(
        points_before=points_before,
        points_after=points_after,
        strain_dict=strain_dict,
    )
    return context, np.asarray(mask, dtype=int), lines_before


def _save_case_npz(path: Path, item: dict[str, Any]) -> None:
    np.savez_compressed(
        path,
        case_id=item["case_id"],
        mapping=item["mapping"],
        selection=item["selection"],
        metadata_source=item["selection_result"].metadata_source,
        synthetic_metadata=item["selection_result"].synthetic_metadata,
        adjacency_raw=item["adjacency_raw"],
        selection_mask=item["selection_mask"],
        adjacency=item["adjacency"],
        covariance=item["covariance"],
        means=item["means"],
        squeezing_r=item["squeezing_r"],
        unitary=item["unitary"],
        graph_diag=np.array(item["graph_diag"], dtype=object),
        covariance_diag=np.array(item["covariance_diag"], dtype=object),
        k_subgraph_diag=np.array(item["k_subgraph_diag"], dtype=object),
        qgate=np.array(item["qgate"], dtype=object),
    )


def _build_report(path: Path, rows: list[dict[str, Any]], args: argparse.Namespace, run_id: str) -> None:
    lines = [
        "# Covariance Mapping Benchmark Report",
        "",
        f"- run_id: `{run_id}`",
        f"- point_type: `{args.point_type}`",
        f"- alpha: `{args.alpha}`",
        f"- mean_photon_per_mode: `{args.mu}`",
        f"- ordering: `{args.ordering}`",
        f"- metadata_csv: `{args.metadata_csv}`",
        f"- synthetic_metadata_pattern: `{args.synthetic_metadata_pattern}`",
        "",
        "## 해석 주의",
        "",
        "material/region CSV가 없을 때 생성된 material/region 선택 룰은 geometry 기반 탐색 라벨입니다.",
        "이 결과는 selection rule 구현 검증용이며 물리적 결론으로 해석하지 않습니다.",
        "",
        "## Summary",
        "",
        "| case | edges | isolated | spectral radius | photon proxy | cutoff risk | synthetic metadata |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {case_id} | {edge_count} | {isolated_nodes} | {spectral_radius:.6g} | "
            "{mean_photon_proxy_total:.6g} | {cutoff_saturation_risk} | {synthetic_metadata} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark(args: argparse.Namespace) -> Path:
    mappings = _split_csv(args.mappings, DEFAULT_MAPPINGS)
    selections = _split_csv(args.selection, DEFAULT_SELECTIONS)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output / run_id
    figures_dir = output_dir / "figures"
    data_dir = output_dir / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    context, ordering_mask, lines_before = _load_context(args)
    metadata = load_or_make_metadata(
        context.points_before,
        args.metadata_csv,
        synthetic_pattern=args.synthetic_metadata_pattern,
    )
    strain_abs = np.abs(strain_matrix(context, signed=True))

    config = {
        "run_id": run_id,
        "excel_path": args.excel_path,
        "before_sheet": _sheet_names(args)[0],
        "after_sheet": _sheet_names(args)[1],
        "point_type": args.point_type,
        "ordering": args.ordering,
        "alpha": args.alpha,
        "mean_photon_per_mode": args.mu,
        "mappings": mappings,
        "selections": selections,
        "selection_strain_quantile": args.selection_strain_quantile,
        "cutoff": args.cutoff,
        "metadata_csv": args.metadata_csv,
        "synthetic_metadata_pattern": args.synthetic_metadata_pattern,
        "metadata_source": metadata.source,
        "synthetic_metadata": metadata.synthetic,
        "dry_run_small": args.dry_run_small,
    }
    (output_dir / "benchmark_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )
    _write_metadata_csv(output_dir / "metadata_labels.csv", context.points_before, metadata)

    case_items: list[dict[str, Any]] = []
    graph_rows: list[dict[str, Any]] = []
    cov_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for mapping_name in mappings:
        mapping = build_mapping(mapping_name, context)
        for selection_name in selections:
            selection = build_selection(
                selection_name,
                adjacency_raw=mapping.adjacency_raw,
                strain_abs=strain_abs,
                metadata=metadata,
                strain_quantile=args.selection_strain_quantile,
            )
            selected = mapping.adjacency_raw * selection.mask.astype(float)
            normalize = mapping.name == "degree_normalized"
            adjacency = finalize_adjacency(selected, alpha=args.alpha, normalize=normalize)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", RuntimeWarning)
                qgate, squeezing_r, unitary = adjacency_to_gbs_qgate(
                    adjacency,
                    mean_photon_per_mode=args.mu,
                )
                covariance, means = qgate_to_covariance(qgate, n_modes=adjacency.shape[0])
                covariance = np.asarray(np.real_if_close(covariance), dtype=float)
                means = np.asarray(np.real_if_close(means), dtype=float)
                warning_messages = sorted({str(warning.message) for warning in caught})
            case_id = _case_id(mapping.name, selection.name)
            graph_diag = graph_diagnostics(adjacency)
            cov_diag = {
                **covariance_diagnostics(covariance, squeezing_r=squeezing_r, cutoff=args.cutoff),
                **covariance_bond_stress(covariance),
            }
            k_diag = k_subgraph_statistics(adjacency)
            item = {
                "case_id": case_id,
                "mapping": mapping.name,
                "selection": selection.name,
                "mapping_result": mapping,
                "selection_result": selection,
                "adjacency_raw": mapping.adjacency_raw,
                "selection_mask": selection.mask,
                "adjacency": adjacency,
                "qgate": qgate,
                "squeezing_r": squeezing_r,
                "unitary": unitary,
                "covariance": covariance,
                "means": means,
                "graph_diag": graph_diag,
                "covariance_diag": cov_diag,
                "k_subgraph_diag": k_diag,
                "warning_count": len(caught),
                "warning_messages": "; ".join(warning_messages[:5]),
            }
            _save_case_npz(data_dir / f"{case_id}.npz", item)
            case_items.append(item)

            base_row = {
                "case_id": case_id,
                "mapping": mapping.name,
                "selection": selection.name,
                "mapping_description_ko": mapping.description_ko,
                "mapping_physical_meaning_ko": mapping.physical_meaning_ko,
                "selection_description_ko": selection.description_ko,
                "selection_physical_meaning_ko": selection.physical_meaning_ko,
                "metadata_source": selection.metadata_source,
                "synthetic_metadata": selection.synthetic_metadata,
                "warning_count": len(caught),
                "warning_messages": "; ".join(warning_messages[:5]),
            }
            graph_rows.append({**base_row, **graph_diag})
            cov_rows.append({**base_row, **cov_diag})
            summary_rows.append({**base_row, **graph_diag, **cov_diag, **k_diag})

    _write_csv(output_dir / "graph_diagnostics.csv", graph_rows)
    _write_csv(output_dir / "covariance_diagnostics.csv", cov_rows)
    _write_csv(output_dir / "benchmark_summary.csv", summary_rows)

    np.savez_compressed(
        output_dir / "benchmark_inputs.npz",
        ordering_mask=ordering_mask,
        points_before=context.points_before[["x", "y", "node_index"]].to_numpy(),
        points_after=context.points_after[["x", "y", "node_index"]].to_numpy(),
        lines_before=lines_before.to_numpy(),
        material=metadata.material,
        region=metadata.region,
    )

    plot_heatmap_grid(case_items, "adjacency", figures_dir / "adjacency_heatmaps.png", "Adjacency matrices")
    plot_heatmap_grid(case_items, "covariance", figures_dir / "covariance_heatmaps.png", "Covariance matrices")
    plot_selection_masks(case_items, figures_dir / "selection_masks.png")
    plot_metadata_layout(context.points_before, metadata.material, metadata.region, figures_dir / "metadata_layout.png")
    plot_diagnostic_matrices(case_items, figures_dir / "diagnostic_matrices.png")
    plot_spectra(case_items, figures_dir / "covariance_spectra.png")
    plot_photon_proxy(case_items, figures_dir / "mean_photon_proxy.png")
    _build_report(output_dir / "benchmark_report.md", summary_rows, args, run_id)

    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark graph-to-covariance mappings before MPS sampling.")
    parser.add_argument("--excel-path", type=Path, default=DEFAULT_EXCEL_PATH)
    parser.add_argument("--point-type", type=int, default=1)
    parser.add_argument("--before-sheet", default=None)
    parser.add_argument("--after-sheet", default=None)
    parser.add_argument("--ordering", choices=["baseline", "snake", "quadrant"], default="snake")
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--mu", type=float, default=0.4, help="Mean photon number per mode for graph_embed.")
    parser.add_argument("--mappings", default=",".join(DEFAULT_MAPPINGS))
    parser.add_argument("--selection", default=",".join(DEFAULT_SELECTIONS))
    parser.add_argument("--selection-strain-quantile", type=float, default=0.7)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--synthetic-metadata-pattern", choices=SYNTHETIC_PATTERNS, default="quadrant")
    parser.add_argument("--cutoff", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("results/covariance-benchmarks"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--dry-run-small", action="store_true", help="Record that this run is a smoke benchmark.")
    return parser.parse_args()


def main() -> None:
    output_dir = run_benchmark(parse_args())
    print(f"saved benchmark: {output_dir}")


if __name__ == "__main__":
    main()
