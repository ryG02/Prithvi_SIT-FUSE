#!/usr/bin/env python3

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
import re
import shutil
import sys

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_tif_files(raw_dir: Path):
    files = []

    for root, _, names in os.walk(raw_dir, followlinks=True):
        for name in names:
            if name.lower().endswith((".tif", ".tiff")):
                files.append(Path(root) / name)

    return sorted(files)


def safe_scene_id(path: Path) -> str:
    name = path.name

    for suffix in [".tif", ".tiff"]:
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
            break

    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def read_wavelength_table(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Wavelength table not found: {path}")

    rows = []

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []

        possible_band_cols = [
            "band_index_1based",
            "band_index",
            "tif_band_index_1based",
        ]

        possible_py_cols = [
            "band_index_python_0based",
            "python_index_0based",
            "band_index_0based",
        ]

        possible_wl_cols = [
            "wavelength_nm",
            "wavelength",
            "wavelength_in_nm",
        ]

        band_col = next((c for c in possible_band_cols if c in fieldnames), None)
        py_col = next((c for c in possible_py_cols if c in fieldnames), None)
        wl_col = next((c for c in possible_wl_cols if c in fieldnames), None)

        if band_col is None or wl_col is None:
            raise RuntimeError(
                f"Cannot find required columns in {path}. "
                f"Found columns: {fieldnames}. "
                f"Need one band index column and one wavelength column."
            )

        for row in reader:
            band_1based = int(row[band_col])

            if py_col is not None and row.get(py_col, "") != "":
                band_0based = int(row[py_col])
            else:
                band_0based = band_1based - 1

            wavelength_nm = float(row[wl_col])

            rows.append({
                "band_index_1based": band_1based,
                "band_index_python_0based": band_0based,
                "wavelength_nm": wavelength_nm,
            })

    rows.sort(key=lambda r: r["band_index_1based"])
    return rows


def wavelength_rule_qc(
    rows,
    min_wavelength,
    max_wavelength,
    gap_threshold_nm,
    gap_buffer_bands,
):
    """
    Rule-based spectral QC.

    Removes bands that are risky as matching candidates:
    1. Non-finite wavelengths
    2. Bands below min_wavelength
    3. Bands above max_wavelength
    4. Bands near large spectral gaps / detector transition regions
    """

    wavelengths = np.array([r["wavelength_nm"] for r in rows], dtype=float)
    n = len(rows)

    rule_valid = np.ones(n, dtype=bool)
    reasons = [[] for _ in range(n)]

    for i, wl in enumerate(wavelengths):
        if not np.isfinite(wl):
            rule_valid[i] = False
            reasons[i].append("non_finite_wavelength")

        if wl < min_wavelength:
            rule_valid[i] = False
            reasons[i].append(f"below_min_wavelength_{min_wavelength}")

        if wl > max_wavelength:
            rule_valid[i] = False
            reasons[i].append(f"above_max_wavelength_{max_wavelength}")

    diffs = np.diff(wavelengths)

    gap_edges = []

    for i, d in enumerate(diffs):
        if np.isfinite(d) and d > gap_threshold_nm:
            left_i = i
            right_i = i + 1
            gap_edges.append((left_i, right_i, float(d)))

    for left_i, right_i, gap_size in gap_edges:
        start = max(0, left_i - gap_buffer_bands + 1)
        end = min(n - 1, right_i + gap_buffer_bands - 1)

        for j in range(start, end + 1):
            rule_valid[j] = False
            reasons[j].append(f"near_large_spectral_gap_{gap_size:.3f}_nm")

    return rule_valid, reasons, gap_edges


def checkpoint_path_for_tif(checkpoint_dir: Path, tif_path: Path):
    scene_id = safe_scene_id(tif_path)
    return checkpoint_dir / f"{scene_id}.npz"


def write_run_config(checkpoint_dir: Path, args, n_bands: int):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    config_path = checkpoint_dir / "_run_config.json"

    new_config = {
        "version": "spectral_qc_checkpoint_v1",
        "n_bands": n_bands,
        "raw_dir": str(args.raw_dir),
        "wavelength_table": str(args.wavelength_table),
        "max_abs_value": args.max_abs_value,
        "note": (
            "Checkpoint stats depend on n_bands, wavelength table, raw tif files, "
            "and max_abs_value. If those change, use --reset-checkpoints."
        ),
    }

    if config_path.exists():
        old_config = json.loads(config_path.read_text())

        if old_config.get("n_bands") != new_config["n_bands"]:
            raise RuntimeError(
                "Existing checkpoints use a different number of bands. "
                "Use --reset-checkpoints to start over."
            )

        if float(old_config.get("max_abs_value")) != float(new_config["max_abs_value"]):
            raise RuntimeError(
                "Existing checkpoints use a different max_abs_value. "
                "Use --reset-checkpoints to start over."
            )

    else:
        config_path.write_text(json.dumps(new_config, indent=2))


def compute_one_tif_stats(tif_path: Path, rows, max_abs_value: float):
    """
    Compute per-band statistics for one tif.

    This function does not decide whether a band is valid or invalid.
    It only computes raw statistics that can later be aggregated globally.
    """

    n_bands = len(rows)

    valid_pixels = np.zeros(n_bands, dtype=np.float64)
    total_pixels = np.zeros(n_bands, dtype=np.float64)
    sum_values = np.zeros(n_bands, dtype=np.float64)
    sumsq_values = np.zeros(n_bands, dtype=np.float64)
    finite_min = np.full(n_bands, np.inf, dtype=np.float64)
    finite_max = np.full(n_bands, -np.inf, dtype=np.float64)

    with rasterio.open(tif_path) as src:
        if src.count != n_bands:
            raise RuntimeError(
                f"Band count mismatch: {tif_path} has {src.count} bands, "
                f"but wavelength table has {n_bands} rows."
            )

        nodata = src.nodata

        for i, r in enumerate(rows):
            band_index = r["band_index_1based"]

            arr = src.read(band_index, masked=True).astype("float32")
            arr = np.ma.asarray(arr).filled(np.nan).astype(np.float32)

            if nodata is not None:
                arr[arr == nodata] = np.nan

            valid = np.isfinite(arr)
            valid &= np.abs(arr) < max_abs_value

            values = arr[valid]

            total_pixels[i] = arr.size
            valid_pixels[i] = values.size

            if values.size > 0:
                values64 = values.astype(np.float64)

                sum_values[i] = float(np.sum(values64))
                sumsq_values[i] = float(np.sum(values64 * values64))
                finite_min[i] = float(np.min(values64))
                finite_max[i] = float(np.max(values64))

    return {
        "valid_pixels": valid_pixels,
        "total_pixels": total_pixels,
        "sum_values": sum_values,
        "sumsq_values": sumsq_values,
        "finite_min": finite_min,
        "finite_max": finite_max,
    }


def save_checkpoint_atomic(checkpoint_path: Path, tif_path: Path, stats: dict):
    """
    Save one tif checkpoint atomically.

    Atomic write prevents partially written checkpoint files if the job is killed.
    """

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")

    with open(tmp_path, "wb") as f:
        np.savez_compressed(
            f,
            source_tif=str(tif_path),
            valid_pixels=stats["valid_pixels"],
            total_pixels=stats["total_pixels"],
            sum_values=stats["sum_values"],
            sumsq_values=stats["sumsq_values"],
            finite_min=stats["finite_min"],
            finite_max=stats["finite_max"],
        )

    os.replace(tmp_path, checkpoint_path)


def load_checkpoint(checkpoint_path: Path):
    with np.load(checkpoint_path, allow_pickle=False) as data:
        return {
            "source_tif": str(data["source_tif"]),
            "valid_pixels": data["valid_pixels"].astype(np.float64),
            "total_pixels": data["total_pixels"].astype(np.float64),
            "sum_values": data["sum_values"].astype(np.float64),
            "sumsq_values": data["sumsq_values"].astype(np.float64),
            "finite_min": data["finite_min"].astype(np.float64),
            "finite_max": data["finite_max"].astype(np.float64),
        }


def _process_one_tif_qc(tif_path, rows, checkpoint_dir, max_abs_value):
    """One process reads one TIFF and writes its independent checkpoint."""
    chk_path = checkpoint_path_for_tif(checkpoint_dir, tif_path)
    stats = compute_one_tif_stats(tif_path, rows, max_abs_value)
    save_checkpoint_atomic(chk_path, tif_path, stats)
    return chk_path


def ensure_checkpoints_for_tifs(
    tif_files, rows, checkpoint_dir, max_abs_value,
    overwrite_checkpoints=False
):
    """Create missing checkpoints in parallel, preserving resume behavior."""

    total = len(tif_files)
    skipped = 0
    pending = []
    seen_paths = set()

    for idx, tif_path in enumerate(tif_files, start=1):
        chk_path = checkpoint_path_for_tif(checkpoint_dir, tif_path)

        if chk_path in seen_paths:
            raise RuntimeError(
                f"Duplicate checkpoint filename for {tif_path}: {chk_path}"
            )
        seen_paths.add(chk_path)

        if chk_path.exists() and not overwrite_checkpoints:
            skipped += 1
            print(
                f"[SKIP] {idx}/{total} checkpoint exists: {tif_path.name}",
                flush=True
            )
        else:
            pending.append((idx, tif_path))

    workers = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))

    print(
        f"[INFO] CPU workers: {workers}; "
        f"pending: {len(pending)}; skipped: {skipped}",
        flush=True
    )

    created = 0

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _process_one_tif_qc,
                tif_path, rows, checkpoint_dir, max_abs_value
            ): (idx, tif_path)
            for idx, tif_path in pending
        }

        for future in as_completed(futures):
            idx, tif_path = futures[future]
            chk_path = future.result()
            created += 1

            print(
                f"[DONE] {idx}/{total} checkpoint saved: "
                f"{chk_path.name} "
                f"({created}/{len(pending)} new)",
                flush=True
            )

    return created, skipped


def aggregate_checkpoints(tif_files, checkpoint_dir, n_bands: int):
    """
    Aggregate all selected tif checkpoints into global per-band statistics.
    """

    valid_pixels_sum = np.zeros(n_bands, dtype=np.float64)
    total_pixels_sum = np.zeros(n_bands, dtype=np.float64)
    sum_values = np.zeros(n_bands, dtype=np.float64)
    sumsq_values = np.zeros(n_bands, dtype=np.float64)
    finite_min = np.full(n_bands, np.inf, dtype=np.float64)
    finite_max = np.full(n_bands, -np.inf, dtype=np.float64)

    checked_files = []

    for tif_path in tif_files:
        chk_path = checkpoint_path_for_tif(checkpoint_dir, tif_path)

        if not chk_path.exists():
            raise RuntimeError(
                f"Missing checkpoint for {tif_path}. "
                f"Expected: {chk_path}"
            )

        ckpt = load_checkpoint(chk_path)

        valid_pixels_sum += ckpt["valid_pixels"]
        total_pixels_sum += ckpt["total_pixels"]
        sum_values += ckpt["sum_values"]
        sumsq_values += ckpt["sumsq_values"]

        finite_min = np.minimum(finite_min, ckpt["finite_min"])
        finite_max = np.maximum(finite_max, ckpt["finite_max"])

        checked_files.append(str(tif_path))

    valid_ratio = valid_pixels_sum / np.maximum(total_pixels_sum, 1.0)

    mean = sum_values / np.maximum(valid_pixels_sum, 1.0)
    variance = (sumsq_values / np.maximum(valid_pixels_sum, 1.0)) - mean * mean
    variance = np.maximum(variance, 0.0)
    std = np.sqrt(variance)

    return {
        "checked_files": checked_files,
        "valid_ratio": valid_ratio,
        "mean": mean,
        "std": std,
        "finite_min": finite_min,
        "finite_max": finite_max,
        "valid_pixels_sum": valid_pixels_sum,
        "total_pixels_sum": total_pixels_sum,
    }


def data_valid_from_stats(stats, min_valid_ratio, min_std):
    n_bands = len(stats["valid_ratio"])

    data_valid = np.ones(n_bands, dtype=bool)
    reasons = [[] for _ in range(n_bands)]

    for i in range(n_bands):
        valid_pixels = stats["valid_pixels_sum"][i]
        valid_ratio = stats["valid_ratio"][i]
        mean = stats["mean"][i]
        std = stats["std"][i]
        finite_min = stats["finite_min"][i]
        finite_max = stats["finite_max"][i]

        if valid_pixels <= 0:
            data_valid[i] = False
            reasons[i].append("no_valid_pixels")

        if valid_ratio < min_valid_ratio:
            data_valid[i] = False
            reasons[i].append(f"low_valid_ratio_{valid_ratio:.6f}")

        if not np.isfinite(std) or std < min_std:
            data_valid[i] = False
            reasons[i].append(f"low_or_nonfinite_std_{std:.6e}")

        if not np.isfinite(mean):
            data_valid[i] = False
            reasons[i].append("nonfinite_mean")

        if not np.isfinite(finite_min) or not np.isfinite(finite_max):
            data_valid[i] = False
            reasons[i].append("nonfinite_min_max")

    return data_valid, reasons


def write_valid_band_table(
    output_csv,
    rows,
    final_valid,
    rule_reasons,
    data_reasons,
    stats,
):
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(output_csv, "w", newline="") as f:
        fieldnames = [
            "band_index_1based",
            "band_index_python_0based",
            "wavelength_nm",
            "is_valid_spectral_band",
            "qc_reason",
            "valid_ratio",
            "mean",
            "std",
            "finite_min",
            "finite_max",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, r in enumerate(rows):
            reasons = []
            reasons.extend(rule_reasons[i])
            reasons.extend(data_reasons[i])

            if final_valid[i] and not reasons:
                reason_text = "valid"
            elif final_valid[i]:
                reason_text = "valid_with_notes:" + "|".join(reasons)
            else:
                reason_text = "|".join(reasons) if reasons else "invalid"

            writer.writerow({
                "band_index_1based": r["band_index_1based"],
                "band_index_python_0based": r["band_index_python_0based"],
                "wavelength_nm": f"{r['wavelength_nm']:.8f}",
                "is_valid_spectral_band": str(bool(final_valid[i])),
                "qc_reason": reason_text,
                "valid_ratio": f"{stats['valid_ratio'][i]:.8f}",
                "mean": f"{stats['mean'][i]:.8e}",
                "std": f"{stats['std'][i]:.8e}",
                "finite_min": f"{stats['finite_min'][i]:.8e}",
                "finite_max": f"{stats['finite_max'][i]:.8e}",
            })


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Perform spectral QC with checkpoint/resume support and create "
            "a valid TEMPO band table before TEMPO-6 matching."
        )
    )

    parser.add_argument(
        "--wavelength-table",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "band_matching_record" / "band_wavelength_table.csv",
        help="Input band-to-wavelength table generated from configs/bands.txt.",
    )

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "l1b_v04",
        help="Directory containing raw 2056-band TEMPO L1B tif files.",
    )

    parser.add_argument(
        "--output-csv",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "v04_band_matching_record" / "valid_band_table.csv",
        help="Output valid band table after spectral QC.",
    )

    parser.add_argument(
        "--summary-json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "v04_band_matching_record" / "spectral_qc_summary.json",
        help="Output spectral QC summary JSON.",
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "v04_band_matching_record" / "spectral_qc_checkpoints",
        help="Directory for per-tif QC checkpoints.",
    )

    parser.add_argument(
        "--reset-checkpoints",
        action="store_true",
        help="Delete existing checkpoints before running.",
    )

    parser.add_argument(
        "--overwrite-checkpoints",
        action="store_true",
        help="Recompute checkpoints even if they already exist.",
    )

    parser.add_argument(
        "--min-wavelength",
        type=float,
        default=340.0,
        help="Remove bands below this wavelength.",
    )

    parser.add_argument(
        "--max-wavelength",
        type=float,
        default=735.0,
        help="Remove bands above this wavelength.",
    )

    parser.add_argument(
        "--gap-threshold-nm",
        type=float,
        default=5.0,
        help="Wavelength jump larger than this is treated as a large spectral gap.",
    )

    parser.add_argument(
        "--gap-buffer-bands",
        type=int,
        default=3,
        help="Remove this many bands around each side of a large spectral gap.",
    )

    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional testing limit. Default None means use all tif files.",
    )

    parser.add_argument(
        "--min-valid-ratio",
        type=float,
        default=0.01,
        help=(
            "Minimum valid pixel ratio required for each spectral band. "
            "Default is 0.01 because TEMPO granules may have large spatial nodata regions."
        ),
    )

    parser.add_argument(
        "--min-std",
        type=float,
        default=1e-10,
        help="Minimum radiance std required for each spectral band.",
    )

    parser.add_argument(
        "--max-abs-value",
        type=float,
        default=1e30,
        help="Values with absolute value larger than this are treated as invalid.",
    )

    args = parser.parse_args()

    rows = read_wavelength_table(args.wavelength_table)
    tif_files_all = find_tif_files(args.raw_dir)

    if not tif_files_all:
        raise FileNotFoundError(f"No tif files found in {args.raw_dir}")

    if args.max_files is not None:
        tif_files = tif_files_all[:args.max_files]
        qc_scope = f"first_{len(tif_files)}_tif_files"
    else:
        tif_files = tif_files_all
        qc_scope = "global_all_tif_files"

    if args.reset_checkpoints and args.checkpoint_dir.exists():
        print(f"[INFO] Removing checkpoint directory: {args.checkpoint_dir}", flush=True)
        shutil.rmtree(args.checkpoint_dir)

    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    write_run_config(
        checkpoint_dir=args.checkpoint_dir,
        args=args,
        n_bands=len(rows),
    )

    print(f"[INFO] Wavelength table: {args.wavelength_table}", flush=True)
    print(f"[INFO] Number of wavelength rows: {len(rows)}", flush=True)
    print(f"[INFO] Raw tif directory: {args.raw_dir}", flush=True)
    print(f"[INFO] Number of tif files found: {len(tif_files_all)}", flush=True)
    print(f"[INFO] QC scope: {qc_scope}", flush=True)
    print(f"[INFO] Number of tif files selected: {len(tif_files)}", flush=True)
    print(f"[INFO] Checkpoint directory: {args.checkpoint_dir}", flush=True)
    print(f"[INFO] min_valid_ratio: {args.min_valid_ratio}", flush=True)
    print(f"[INFO] min_std: {args.min_std}", flush=True)

    rule_valid, rule_reasons, gap_edges = wavelength_rule_qc(
        rows=rows,
        min_wavelength=args.min_wavelength,
        max_wavelength=args.max_wavelength,
        gap_threshold_nm=args.gap_threshold_nm,
        gap_buffer_bands=args.gap_buffer_bands,
    )

    created_count, skipped_count = ensure_checkpoints_for_tifs(
        tif_files=tif_files,
        rows=rows,
        checkpoint_dir=args.checkpoint_dir,
        max_abs_value=args.max_abs_value,
        overwrite_checkpoints=args.overwrite_checkpoints,
    )

    print("\n[INFO] Aggregating checkpoints...", flush=True)

    stats = aggregate_checkpoints(
        tif_files=tif_files,
        checkpoint_dir=args.checkpoint_dir,
        n_bands=len(rows),
    )

    data_valid, data_reasons = data_valid_from_stats(
        stats=stats,
        min_valid_ratio=args.min_valid_ratio,
        min_std=args.min_std,
    )

    final_valid = rule_valid & data_valid

    write_valid_band_table(
        output_csv=args.output_csv,
        rows=rows,
        final_valid=final_valid,
        rule_reasons=rule_reasons,
        data_reasons=data_reasons,
        stats=stats,
    )

    summary = {
        "input_wavelength_table": str(args.wavelength_table),
        "raw_dir": str(args.raw_dir),
        "output_valid_band_table": str(args.output_csv),
        "checkpoint_dir": str(args.checkpoint_dir),
        "qc_scope": qc_scope,
        "qc_parameters": {
            "min_wavelength": args.min_wavelength,
            "max_wavelength": args.max_wavelength,
            "gap_threshold_nm": args.gap_threshold_nm,
            "gap_buffer_bands": args.gap_buffer_bands,
            "max_files": args.max_files,
            "min_valid_ratio": args.min_valid_ratio,
            "min_std": args.min_std,
            "max_abs_value": args.max_abs_value,
        },
        "number_of_input_bands": len(rows),
        "number_of_valid_bands": int(np.sum(final_valid)),
        "number_of_invalid_bands": int(len(rows) - np.sum(final_valid)),
        "number_of_tif_files_found": len(tif_files_all),
        "number_of_tif_files_selected": len(tif_files),
        "number_of_tif_files_checked": len(stats["checked_files"]),
        "checkpoints_created_this_run": created_count,
        "checkpoints_skipped_existing_this_run": skipped_count,
        "large_spectral_gaps": [
            {
                "left_band_index_1based": rows[left]["band_index_1based"],
                "left_wavelength_nm": rows[left]["wavelength_nm"],
                "right_band_index_1based": rows[right]["band_index_1based"],
                "right_wavelength_nm": rows[right]["wavelength_nm"],
                "gap_nm": float(gap),
            }
            for left, right, gap in gap_edges
        ],
        "checked_files": stats["checked_files"],
        "note": (
            "This spectral QC uses checkpoint/resume. Each completed tif has a per-tif "
            "checkpoint. Rerunning the script skips existing checkpoints and continues "
            "from unfinished tif files. The final valid_band_table.csv is generated by "
            "aggregating all selected checkpoints."
        ),
    }

    with open(args.summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[OK] Spectral QC finished.", flush=True)
    print(f"[OK] Valid band table: {args.output_csv}", flush=True)
    print(f"[OK] Summary JSON: {args.summary_json}", flush=True)
    print(f"[SUMMARY] input bands  : {len(rows)}", flush=True)
    print(f"[SUMMARY] valid bands  : {int(np.sum(final_valid))}", flush=True)
    print(f"[SUMMARY] invalid bands: {int(len(rows) - np.sum(final_valid))}", flush=True)
    print(f"[SUMMARY] tif selected : {len(tif_files)}", flush=True)
    print(f"[SUMMARY] tif checked  : {len(stats['checked_files'])}", flush=True)
    print(f"[SUMMARY] ckpt created : {created_count}", flush=True)
    print(f"[SUMMARY] ckpt skipped : {skipped_count}", flush=True)

    if gap_edges:
        print("\n[INFO] Large spectral gaps detected:", flush=True)
        for left, right, gap in gap_edges:
            print(
                f"  band {rows[left]['band_index_1based']} "
                f"({rows[left]['wavelength_nm']:.3f} nm) -> "
                f"band {rows[right]['band_index_1based']} "
                f"({rows[right]['wavelength_nm']:.3f} nm), "
                f"gap={gap:.3f} nm",
                flush=True,
            )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr, flush=True)
        sys.exit(1)
