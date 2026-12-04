#!/usr/bin/env python3

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
import re
import sys
import traceback

import numpy as np
import rasterio


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET_ORDER = [360, 410, 470, 560, 660, 720]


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


def load_band_matching(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Band matching CSV not found: {csv_path}")

    rows = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)

        required = {
            "target_wavelength_nm",
            "matched_wavelength_nm",
            "wavelength_difference_nm",
            "tif_band_index_1based",
            "band_index_python_0based",
            "band_meaning",
        }

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"Band matching CSV missing columns: {missing}")

        for row in reader:
            rows.append({
                "target_wavelength_nm": float(row["target_wavelength_nm"]),
                "matched_wavelength_nm": float(row["matched_wavelength_nm"]),
                "wavelength_difference_nm": float(row["wavelength_difference_nm"]),
                "tif_band_index_1based": int(row["tif_band_index_1based"]),
                "band_index_python_0based": int(row["band_index_python_0based"]),
                "band_meaning": row.get("band_meaning", ""),
            })

    def sort_key(r):
        target = int(round(r["target_wavelength_nm"]))
        return TARGET_ORDER.index(target) if target in TARGET_ORDER else 999

    rows.sort(key=sort_key)

    if len(rows) != 6:
        raise RuntimeError(f"Expected 6 rows in band matching CSV, got {len(rows)}.")

    return rows


def read_selected_bands(source_tif: Path, rows):
    band_arrays = []
    band_metadata = []

    with rasterio.open(source_tif) as src:
        for r in rows:
            band_index = r["tif_band_index_1based"]

            if band_index < 1 or band_index > src.count:
                raise RuntimeError(
                    f"Band index {band_index} is out of range for {source_tif}. "
                    f"This tif has {src.count} bands."
                )

            arr = src.read(band_index, masked=True).astype("float32")
            arr = np.ma.asarray(arr).filled(np.nan).astype(np.float32)

            nodata = src.nodata
            if nodata is not None:
                arr[arr == nodata] = np.nan

            band_arrays.append(arr)

            band_metadata.append({
                "target_wavelength_nm": r["target_wavelength_nm"],
                "matched_wavelength_nm": r["matched_wavelength_nm"],
                "wavelength_difference_nm": r["wavelength_difference_nm"],
                "source_tif_band_index_1based": band_index,
                "source_python_index_0based": r["band_index_python_0based"],
                "band_meaning": r["band_meaning"],
            })

    shapes = [arr.shape for arr in band_arrays]
    if len(set(shapes)) != 1:
        raise RuntimeError(f"Selected bands have different shapes in {source_tif}: {shapes}")

    raw_cube = np.stack(band_arrays, axis=-1).astype(np.float32)
    return raw_cube, band_metadata


def compute_valid_mask(cube: np.ndarray):
    valid = np.all(np.isfinite(cube), axis=2)
    valid &= np.all(np.abs(cube) < 1e30, axis=2)
    return valid


def compute_channel_stats(cube: np.ndarray, valid_mask: np.ndarray):
    means = []
    stds = []

    for c in range(cube.shape[2]):
        values = cube[:, :, c][valid_mask]
        values = values[np.isfinite(values)]

        if values.size == 0:
            raise RuntimeError(f"No valid pixels for channel {c}.")

        mean = float(np.mean(values))
        std = float(np.std(values))

        if not np.isfinite(std) or std < 1e-6:
            std = 1.0

        means.append(mean)
        stds.append(std)

    return means, stds


def normalize_cube(cube: np.ndarray, valid_mask: np.ndarray, means, stds):
    mean_arr = np.asarray(means, dtype=np.float32).reshape(1, 1, -1)
    std_arr = np.asarray(stds, dtype=np.float32).reshape(1, 1, -1)

    norm = (cube.astype(np.float32) - mean_arr) / std_arr
    norm[~np.isfinite(norm)] = 0.0
    norm[~valid_mask] = 0.0

    return norm.astype(np.float32)


def save_feature_tif(out_tif: Path, norm_cube: np.ndarray, valid_mask: np.ndarray, source_tif: Path, rows):
    tif_nodata = -99999.0

    with rasterio.open(source_tif) as src:
        profile = src.profile.copy()

    profile.update(
        count=6,
        dtype="float32",
        nodata=tif_nodata,
        compress="deflate",
        BIGTIFF="IF_SAFER",
    )

    with rasterio.open(out_tif, "w", **profile) as dst:
        for i in range(6):
            band = norm_cube[:, :, i].astype(np.float32).copy()
            band[~valid_mask] = tif_nodata

            dst.write(band, i + 1)

            target_nm = rows[i]["target_wavelength_nm"]
            matched_nm = rows[i]["matched_wavelength_nm"]
            tif_band = rows[i]["tif_band_index_1based"]

            dst.set_band_description(
                i + 1,
                f"target {target_nm:.0f} nm; matched {matched_nm:.5f} nm; source tif band {tif_band}"
            )

            dst.update_tags(
                i + 1,
                target_wavelength_nm=str(target_nm),
                matched_wavelength_nm=str(matched_nm),
                source_tif_band_1based=str(tif_band),
                band_meaning=rows[i]["band_meaning"],
            )

        dst.update_tags(
            product="TEMPO-6 normalized feature map",
            channel_order="360,410,470,560,660,720 nm",
            source_tif=str(source_tif),
        )


def save_mask_tif(out_tif: Path, valid_mask: np.ndarray, source_tif: Path):
    with rasterio.open(source_tif) as src:
        profile = src.profile.copy()

    profile.update(
        count=1,
        dtype="uint8",
        nodata=0,
        compress="deflate",
        BIGTIFF="IF_SAFER",
    )

    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(valid_mask.astype(np.uint8), 1)
        dst.set_band_description(1, "valid pixel mask")
        dst.update_tags(product="TEMPO-6 valid pixel mask", valid_value="1", invalid_value="0")


def process_one_tif(source_tif: Path, rows, output_dir: Path, overwrite: bool = False):
    scene_id = safe_scene_id(source_tif)

    feature_npy_path = output_dir / f"{scene_id}_tempo6.npy"
    feature_tif_path = output_dir / f"{scene_id}_tempo6.tif"
    mask_npy_path = output_dir / f"{scene_id}_valid_mask.npy"
    mask_tif_path = output_dir / f"{scene_id}_valid_mask.tif"
    stats_path = output_dir / f"{scene_id}_normalization_stats.json"
    metadata_path = output_dir / f"{scene_id}_metadata.json"

    if feature_npy_path.exists() and feature_tif_path.exists() and not overwrite:
        return {
            "scene_id": scene_id,
            "source_tif": str(source_tif),
            "status": "skipped_exists",
            "feature_npy": str(feature_npy_path),
            "feature_tif": str(feature_tif_path),
            "valid_pixels": "",
            "total_pixels": "",
            "error": "",
        }

    raw_cube, band_metadata = read_selected_bands(source_tif, rows)
    valid_mask = compute_valid_mask(raw_cube)

    if valid_mask.sum() == 0:
        raise RuntimeError(f"No valid pixels found in {source_tif}")

    means, stds = compute_channel_stats(raw_cube, valid_mask)
    norm_cube = normalize_cube(raw_cube, valid_mask, means, stds)

    np.save(feature_npy_path, norm_cube)
    np.save(mask_npy_path, valid_mask.astype(np.uint8))

    save_feature_tif(feature_tif_path, norm_cube, valid_mask, source_tif, rows)
    save_mask_tif(mask_tif_path, valid_mask, source_tif)

    stats = {
        "scene_id": scene_id,
        "source_tif": str(source_tif),
        "normalization": "per_scene_per_channel_mean_std",
        "channel_order_target_nm": [r["target_wavelength_nm"] for r in rows],
        "channel_order_matched_nm": [r["matched_wavelength_nm"] for r in rows],
        "tif_band_indices_1based": [r["tif_band_index_1based"] for r in rows],
        "mean": means,
        "std": stds,
        "note": (
            "These stats were computed per scene. This is suitable for minimal pipeline testing. "
            "For formal training, compute fixed mean/std from training scenes and reuse them."
        ),
    }

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    metadata = {
        "scene_id": scene_id,
        "source_tif": str(source_tif),
        "feature_npy_path": str(feature_npy_path),
        "feature_tif_path": str(feature_tif_path),
        "valid_mask_npy_path": str(mask_npy_path),
        "valid_mask_tif_path": str(mask_tif_path),
        "normalization_stats_path": str(stats_path),
        "feature_shape_hwc": list(norm_cube.shape),
        "raw_cube_shape_hwc": list(raw_cube.shape),
        "valid_pixel_count": int(valid_mask.sum()),
        "total_pixel_count": int(valid_mask.size),
        "channel_order": band_metadata,
    }

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return {
        "scene_id": scene_id,
        "source_tif": str(source_tif),
        "status": "ok",
        "feature_npy": str(feature_npy_path),
        "feature_tif": str(feature_tif_path),
        "valid_pixels": int(valid_mask.sum()),
        "total_pixels": int(valid_mask.size),
        "error": "",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Batch process all TEMPO L1B multi-band tif files into TEMPO-6 feature maps."
    )

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "l1b_v04",
        help="Directory containing raw 2056-band TEMPO L1B tif files.",
    )

    parser.add_argument(
        "--band-csv",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "v04_band_matching_record" / "tempo6_band_matching_qc.csv",
        help="TEMPO-6 band matching CSV.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "v04" / "tempo6_bands",
        help="Output directory for feature maps.",
    )

    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional limit for testing, e.g. --max-files 3.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs.",
    )

    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_band_matching(args.band_csv)
    tif_files = find_tif_files(args.raw_dir)

    if args.max_files is not None:
        tif_files = tif_files[:args.max_files]

    print(f"[INFO] Raw directory: {args.raw_dir}")
    print(f"[INFO] Found {len(tif_files)} tif files to process.")
    print(f"[INFO] Band CSV: {args.band_csv}")
    print("[INFO] TEMPO-6 band indices:")
    for r in rows:
        print(
            f"  target {r['target_wavelength_nm']:.0f} nm -> "
            f"matched {r['matched_wavelength_nm']:.5f} nm -> "
            f"tif band {r['tif_band_index_1based']}"
        )

    summary_rows = [None] * len(tif_files)

    # Prevent concurrent writes to the same scene filename.
    scene_ids = [safe_scene_id(p) for p in tif_files]
    if len(set(scene_ids)) != len(scene_ids):
        raise RuntimeError(
            "Duplicate scene IDs found; parallel writes would conflict."
        )

    with ProcessPoolExecutor(max_workers=4) as executor:

        futures = {
            executor.submit(
                process_one_tif,
                source_tif=tif_path,
                rows=rows,
                output_dir=args.output_dir,
                overwrite=args.overwrite,
            ): (idx, tif_path)
            for idx, tif_path in enumerate(tif_files, start=1)
        }

        for future in as_completed(futures):
            idx, tif_path = futures[future]

            print(
                f"\\n[{idx}/{len(tif_files)}] Processing {tif_path.name}",
                flush=True
            )

            try:
                result = future.result()

                print(f"  status: {result['status']}", flush=True)

                if result["status"] == "ok":
                    print(f"  feature npy: {result['feature_npy']}", flush=True)
                    print(f"  feature tif: {result['feature_tif']}", flush=True)
                    print(
                        f"  valid pixels: {result['valid_pixels']} / "
                        f"{result['total_pixels']}",
                        flush=True
                    )

                summary_rows[idx - 1] = result

            except Exception as e:
                print(f"  [ERROR] {e}", flush=True)
                traceback.print_exc()

                summary_rows[idx - 1] = {
                    "scene_id": safe_scene_id(tif_path),
                    "source_tif": str(tif_path),
                    "status": "error",
                    "feature_npy": "",
                    "feature_tif": "",
                    "valid_pixels": "",
                    "total_pixels": "",
                    "error": str(e),
                }

    summary_csv = args.output_dir / "batch_processing_summary.csv"

    with open(summary_csv, "w", newline="") as f:
        fieldnames = [
            "scene_id",
            "source_tif",
            "status",
            "feature_npy",
            "feature_tif",
            "valid_pixels",
            "total_pixels",
            "error",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    ok_count = sum(1 for r in summary_rows if r["status"] == "ok")
    skipped_count = sum(1 for r in summary_rows if r["status"] == "skipped_exists")
    error_count = sum(1 for r in summary_rows if r["status"] == "error")

    print("\n[SUMMARY]")
    print(f"  ok      : {ok_count}")
    print(f"  skipped : {skipped_count}")
    print(f"  errors  : {error_count}")
    print(f"  summary : {summary_csv}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[FATAL ERROR] {e}", file=sys.stderr)
        sys.exit(1)
