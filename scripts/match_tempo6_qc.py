#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import json
import os
import sys

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TARGET_BANDS = [
    {
        "target_wavelength_nm": 360.0,
        "band_meaning": "UV aerosol-sensitive",
    },
    {
        "target_wavelength_nm": 410.0,
        "band_meaning": "violet / blue, smoke scattering",
    },
    {
        "target_wavelength_nm": 470.0,
        "band_meaning": "blue-like",
    },
    {
        "target_wavelength_nm": 560.0,
        "band_meaning": "green-like",
    },
    {
        "target_wavelength_nm": 660.0,
        "band_meaning": "red-like",
    },
    {
        "target_wavelength_nm": 720.0,
        "band_meaning": "upper VIS / red-edge-like",
    },
]


def find_first_tif(raw_dir: Path):
    for root, _, names in os.walk(raw_dir, followlinks=True):
        for name in sorted(names):
            if name.lower().endswith((".tif", ".tiff")):
                return Path(root) / name
    raise FileNotFoundError(f"No tif files found in {raw_dir}")


def load_valid_band_table(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Valid band table not found: {path}")

    rows = []

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []

        required = {
            "band_index_1based",
            "band_index_python_0based",
            "wavelength_nm",
            "is_valid_spectral_band",
            "qc_reason",
        }

        missing = required - set(fieldnames)
        if missing:
            raise RuntimeError(f"Valid band table missing columns: {missing}")

        for row in reader:
            is_valid = row["is_valid_spectral_band"].strip().lower() == "true"

            rows.append({
                "band_index_1based": int(row["band_index_1based"]),
                "band_index_python_0based": int(row["band_index_python_0based"]),
                "wavelength_nm": float(row["wavelength_nm"]),
                "is_valid_spectral_band": is_valid,
                "qc_reason": row["qc_reason"],
            })

    rows.sort(key=lambda r: r["band_index_1based"])
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Match TEMPO-6 target wavelengths using only QC-valid spectral bands."
    )

    parser.add_argument(
        "--valid-band-table",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "v04_band_matching_record" / "valid_band_table.csv",
    )

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "l1b_v04",
    )

    parser.add_argument(
        "--output-csv",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "v04_band_matching_record" / "tempo6_band_matching_qc.csv",
    )

    parser.add_argument(
        "--summary-json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "v04_band_matching_record" / "tempo6_band_matching_qc_summary.json",
    )

    args = parser.parse_args()

    rows = load_valid_band_table(args.valid_band_table)
    valid_rows = [r for r in rows if r["is_valid_spectral_band"]]

    if not valid_rows:
        raise RuntimeError("No valid spectral bands found. Check spectral QC thresholds.")

    first_tif = find_first_tif(args.raw_dir)

    with rasterio.open(first_tif) as src:
        tif_band_count = src.count

    if tif_band_count != len(rows):
        raise RuntimeError(
            f"Band count mismatch: first tif has {tif_band_count} bands, "
            f"valid band table has {len(rows)} rows."
        )

    print(f"[INFO] Valid band table: {args.valid_band_table}")
    print(f"[INFO] First tif for band-count check: {first_tif}")
    print(f"[INFO] TIF band count: {tif_band_count}")
    print(f"[INFO] Total bands in table: {len(rows)}")
    print(f"[INFO] QC-valid bands: {len(valid_rows)}")

    matched_rows = []

    valid_wavelengths = np.array([r["wavelength_nm"] for r in valid_rows], dtype=float)

    for target in TARGET_BANDS:
        target_nm = target["target_wavelength_nm"]

        diffs = np.abs(valid_wavelengths - target_nm)
        best_idx = int(np.argmin(diffs))
        best = valid_rows[best_idx]

        matched = {
            "target_wavelength_nm": target_nm,
            "matched_wavelength_nm": best["wavelength_nm"],
            "wavelength_difference_nm": abs(best["wavelength_nm"] - target_nm),
            "tif_band_index_1based": best["band_index_1based"],
            "band_index_python_0based": best["band_index_python_0based"],
            "band_index_1based": best["band_index_1based"],
            "band_meaning": target["band_meaning"],
            "source_tif": str(first_tif),
            "spectral_qc_status": "matched_from_valid_bands",
            "matched_band_qc_reason": best["qc_reason"],
        }

        matched_rows.append(matched)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(args.output_csv, "w", newline="") as f:
        fieldnames = [
            "target_wavelength_nm",
            "matched_wavelength_nm",
            "wavelength_difference_nm",
            "tif_band_index_1based",
            "band_index_python_0based",
            "band_index_1based",
            "band_meaning",
            "source_tif",
            "spectral_qc_status",
            "matched_band_qc_reason",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(matched_rows)

    summary = {
        "valid_band_table": str(args.valid_band_table),
        "output_csv": str(args.output_csv),
        "first_tif_for_band_count_check": str(first_tif),
        "tif_band_count": tif_band_count,
        "total_bands_in_valid_table": len(rows),
        "number_of_qc_valid_bands": len(valid_rows),
        "matched_bands": matched_rows,
        "note": "TEMPO-6 targets were matched only from spectral-QC-valid bands.",
    }

    with open(args.summary_json, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[OK] QC-based TEMPO-6 matching finished.")
    print(f"[OK] Output CSV: {args.output_csv}")
    print(f"[OK] Summary JSON: {args.summary_json}")
    print("\n[RESULT] QC-based TEMPO-6 matching:")
    for r in matched_rows:
        print(
            f"  target {r['target_wavelength_nm']:7.1f} nm -> "
            f"matched {r['matched_wavelength_nm']:10.5f} nm | "
            f"diff {r['wavelength_difference_nm']:8.5f} nm | "
            f"tif band {r['tif_band_index_1based']:5d} | "
            f"{r['band_meaning']}"
        )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

