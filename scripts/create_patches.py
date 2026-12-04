#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]


PATCH_MANIFEST_COLUMNS = [
    "patch_id",
    "scene_id",
    "split",
    "patch_npy",
    "mask_npy",
    "source_feature_npy",
    "source_mask_npy",
    "row_start",
    "row_end",
    "col_start",
    "col_end",
    "original_height",
    "original_width",
    "padded_height",
    "padded_width",
    "patch_size",
    "stride",
    "channels",
    "output_layout",
    "valid_pixels",
    "total_pixels",
    "valid_fraction",
]


def atomic_save_npy(path: Path, array: np.ndarray):
    """
    Save a numpy file atomically.

    Avoids leaving a half-written .npy file if a Slurm job is killed during writing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with open(tmp_path, "wb") as f:
        np.save(f, array)

    os.replace(tmp_path, path)


def atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with open(tmp_path, "w") as f:
        f.write(text)

    os.replace(tmp_path, path)


def atomic_write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with open(tmp_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    os.replace(tmp_path, path)


def find_feature_maps(input_dir: Path):
    """
    Find all TEMPO-6 feature map npy files.
    """
    return sorted(input_dir.glob("*_tempo6.npy"))


def get_scene_id_from_feature_path(feature_path: Path):
    """
    Example:
    TEMPO_RAD_L1_V03_20240724T003724Z_S017G05_tempo6.npy
    ->
    TEMPO_RAD_L1_V03_20240724T003724Z_S017G05
    """
    name = feature_path.name

    if not name.endswith("_tempo6.npy"):
        raise ValueError(f"Feature file does not end with _tempo6.npy: {feature_path}")

    return name[: -len("_tempo6.npy")]


def get_mask_path_from_scene_id(input_dir: Path, scene_id: str):
    return input_dir / f"{scene_id}_valid_mask.npy"


def load_feature_cube(feature_path: Path, expected_channels: int):
    """
    Load feature map and return H x W x C.

    Supports:
    - H x W x C
    - C x H x W
    """
    cube = np.load(feature_path)

    if cube.ndim != 3:
        raise RuntimeError(
            f"Feature cube must be 3D, but got shape {cube.shape}: {feature_path}"
        )

    if cube.shape[-1] == expected_channels:
        cube_hwc = cube

    elif cube.shape[0] == expected_channels:
        cube_hwc = np.moveaxis(cube, 0, -1)

    else:
        raise RuntimeError(
            f"Cannot infer channel dimension for {feature_path}. "
            f"Expected {expected_channels} channels, got shape {cube.shape}."
        )

    return cube_hwc.astype(np.float32, copy=False)


def load_valid_mask(mask_path: Path):
    """
    Load valid mask and return boolean H x W.
    """
    mask = np.load(mask_path)

    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[:, :, 0]

    if mask.ndim != 2:
        raise RuntimeError(f"Mask must be 2D, but got shape {mask.shape}: {mask_path}")

    return mask.astype(bool)


def get_patch_positions(length: int, patch_size: int, stride: int):
    """
    Generate patch start positions.

    If length is smaller than patch_size, return [0].
    If length is larger, use stride and also include the final edge position
    so the full image extent is covered.
    """
    if length <= patch_size:
        return [0]

    positions = list(range(0, length - patch_size + 1, stride))
    final_start = length - patch_size

    if positions[-1] != final_start:
        positions.append(final_start)

    return positions


def pad_cube_and_mask(cube_hwc: np.ndarray, mask_hw: np.ndarray, patch_size: int):
    """
    Pad feature cube and mask if height or width is smaller than patch_size.

    Feature padding value: 0.0
    Mask padding value: False
    """
    height, width, channels = cube_hwc.shape

    pad_h = max(0, patch_size - height)
    pad_w = max(0, patch_size - width)

    if pad_h == 0 and pad_w == 0:
        return cube_hwc, mask_hw

    cube_padded = np.pad(
        cube_hwc,
        pad_width=((0, pad_h), (0, pad_w), (0, 0)),
        mode="constant",
        constant_values=0.0,
    )

    mask_padded = np.pad(
        mask_hw,
        pad_width=((0, pad_h), (0, pad_w)),
        mode="constant",
        constant_values=False,
    )

    return cube_padded, mask_padded


def assign_split_from_scene_id(scene_id: str, train_frac: float, val_frac: float):
    """Original DBN train scenes; all remaining scenes are test."""
    import re

    def key(value):
        m = re.search(
            r"(\d{8}T\d{6}Z_S\d{3}G\d{2})",
            str(value), re.IGNORECASE
        )
        if not m:
            raise ValueError(f"Invalid TEMPO scene ID: {value}")
        return m.group(1).upper()

    if not hasattr(assign_split_from_scene_id, "_train_keys"):
        ref = PROJECT_ROOT / "data/pri_ps48_dbn/scene_split.csv"

        with ref.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []

            sc = next(
                (c for c in cols if c.lower() in
                 ("scene_id", "scene", "scene_name",
                  "filename", "file_name")), None
            )
            sp = next(
                (c for c in cols if c.lower() in
                 ("split", "dbn_split", "dataset_split", "subset")),
                None
            )

            if sc is None or sp is None:
                raise RuntimeError(f"Unexpected DBN columns: {cols}")

            keys = {
                key(r[sc]) for r in reader
                if r[sp].strip().lower() == "train"
            }

        if len(keys) != 97:
            raise RuntimeError("Expected 97 DBN training scenes")

        assign_split_from_scene_id._train_keys = keys

    return (
        "train"
        if key(scene_id) in assign_split_from_scene_id._train_keys
        else "test"
    )


def make_patch_array(patch_hwc: np.ndarray, output_layout: str):
    """
    Convert H x W x C patch to Prithvi/PyTorch-friendly layout.

    CHW  -> C x H x W
    TCHW -> 1 x C x H x W
    """
    patch_chw = np.moveaxis(patch_hwc, -1, 0).astype(np.float32, copy=False)

    if output_layout == "CHW":
        return patch_chw

    if output_layout == "TCHW":
        return patch_chw[None, :, :, :]

    raise ValueError(f"Unsupported output layout: {output_layout}")


def scene_done_path(done_dir: Path, scene_id: str):
    return done_dir / f"{scene_id}_DONE.json"


def scene_manifest_path(per_scene_manifest_dir: Path, scene_id: str):
    return per_scene_manifest_dir / f"{scene_id}_patch_manifest.csv"


def cleanup_partial_scene_outputs(output_dir: Path, scene_id: str):
    """
    If a previous Slurm job was killed in the middle of this scene, it may have
    partial patch files but no DONE marker. Remove partial files before redoing
    this scene.
    """
    patch_dir = output_dir / "patches_npy"
    mask_dir = output_dir / "masks_npy"
    per_scene_manifest_dir = output_dir / "manifests" / "per_scene"
    done_dir = output_dir / "checkpoints"

    patterns = [
        patch_dir / f"{scene_id}_r*_c*_ps*.npy",
        mask_dir / f"{scene_id}_r*_c*_ps*_mask.npy",
    ]

    for pattern in patterns:
        for path in pattern.parent.glob(pattern.name):
            path.unlink(missing_ok=True)

    scene_manifest_path(per_scene_manifest_dir, scene_id).unlink(missing_ok=True)
    scene_done_path(done_dir, scene_id).unlink(missing_ok=True)


def process_one_scene(
    feature_path: Path,
    input_dir: Path,
    output_dir: Path,
    patch_size: int,
    stride: int,
    min_valid_fraction: float,
    expected_channels: int,
    output_layout: str,
    train_frac: float,
    val_frac: float,
    overwrite: bool,
    max_abs_value: float,
):
    scene_id = get_scene_id_from_feature_path(feature_path)
    mask_path = get_mask_path_from_scene_id(input_dir, scene_id)

    if not mask_path.exists():
        raise FileNotFoundError(f"Cannot find valid mask for {scene_id}: {mask_path}")

    patch_dir = output_dir / "patches_npy"
    mask_dir = output_dir / "masks_npy"
    per_scene_manifest_dir = output_dir / "manifests" / "per_scene"
    done_dir = output_dir / "checkpoints"

    done_path = scene_done_path(done_dir, scene_id)

    if done_path.exists() and not overwrite:
        done_info = json.loads(done_path.read_text())
        return {
            "scene_id": scene_id,
            "status": "skipped_done",
            "patches_saved": done_info.get("patches_saved", 0),
            "patches_rejected": done_info.get("patches_rejected", 0),
            "done_path": str(done_path),
        }

    cleanup_partial_scene_outputs(output_dir, scene_id)

    cube_hwc = load_feature_cube(feature_path, expected_channels=expected_channels)
    mask_hw = load_valid_mask(mask_path)

    if cube_hwc.shape[:2] != mask_hw.shape:
        raise RuntimeError(
            f"Feature and mask shape mismatch for {scene_id}: "
            f"feature {cube_hwc.shape[:2]}, mask {mask_hw.shape}"
        )

    original_height, original_width, channels = cube_hwc.shape

    finite_mask = np.all(np.isfinite(cube_hwc), axis=-1)
    finite_mask &= np.all(np.abs(cube_hwc) < max_abs_value, axis=-1)
    mask_hw = mask_hw & finite_mask

    cube_padded, mask_padded = pad_cube_and_mask(
        cube_hwc=cube_hwc,
        mask_hw=mask_hw,
        patch_size=patch_size,
    )

    padded_height, padded_width, _ = cube_padded.shape

    row_positions = get_patch_positions(
        length=padded_height,
        patch_size=patch_size,
        stride=stride,
    )

    col_positions = get_patch_positions(
        length=padded_width,
        patch_size=patch_size,
        stride=stride,
    )

    split = assign_split_from_scene_id(
        scene_id=scene_id,
        train_frac=train_frac,
        val_frac=val_frac,
    )

    rows = []
    patches_saved = 0
    patches_rejected = 0

    for row_start in row_positions:
        row_end = row_start + patch_size

        for col_start in col_positions:
            col_end = col_start + patch_size

            patch_hwc = cube_padded[row_start:row_end, col_start:col_end, :]
            patch_mask = mask_padded[row_start:row_end, col_start:col_end]

            valid_pixels = int(np.sum(patch_mask))
            total_pixels = int(patch_mask.size)
            valid_fraction = valid_pixels / total_pixels

            if valid_fraction < min_valid_fraction:
                patches_rejected += 1
                continue

            patch_id = (
                f"{scene_id}"
                f"_r{row_start:04d}_c{col_start:04d}"
                f"_ps{patch_size}"
            )

            patch_array = make_patch_array(
                patch_hwc=patch_hwc,
                output_layout=output_layout,
            )

            mask_array = patch_mask.astype(np.uint8)

            patch_npy = patch_dir / f"{patch_id}.npy"
            mask_npy = mask_dir / f"{patch_id}_mask.npy"

            atomic_save_npy(patch_npy, patch_array)
            atomic_save_npy(mask_npy, mask_array)

            rows.append({
                "patch_id": patch_id,
                "scene_id": scene_id,
                "split": split,
                "patch_npy": str(patch_npy),
                "mask_npy": str(mask_npy),
                "source_feature_npy": str(feature_path),
                "source_mask_npy": str(mask_path),
                "row_start": row_start,
                "row_end": row_end,
                "col_start": col_start,
                "col_end": col_end,
                "original_height": original_height,
                "original_width": original_width,
                "padded_height": padded_height,
                "padded_width": padded_width,
                "patch_size": patch_size,
                "stride": stride,
                "channels": channels,
                "output_layout": output_layout,
                "valid_pixels": valid_pixels,
                "total_pixels": total_pixels,
                "valid_fraction": f"{valid_fraction:.8f}",
            })

            patches_saved += 1

    scene_manifest = scene_manifest_path(per_scene_manifest_dir, scene_id)
    atomic_write_csv(
        path=scene_manifest,
        rows=rows,
        fieldnames=PATCH_MANIFEST_COLUMNS,
    )

    done_info = {
        "scene_id": scene_id,
        "status": "done",
        "source_feature_npy": str(feature_path),
        "source_mask_npy": str(mask_path),
        "scene_manifest": str(scene_manifest),
        "original_height": original_height,
        "original_width": original_width,
        "padded_height": padded_height,
        "padded_width": padded_width,
        "channels": channels,
        "patch_size": patch_size,
        "stride": stride,
        "output_layout": output_layout,
        "min_valid_fraction": min_valid_fraction,
        "split": split,
        "row_positions": row_positions,
        "col_positions": col_positions,
        "candidate_patches": len(row_positions) * len(col_positions),
        "patches_saved": patches_saved,
        "patches_rejected": patches_rejected,
    }

    atomic_write_text(done_path, json.dumps(done_info, indent=2))

    return {
        "scene_id": scene_id,
        "status": "ok",
        "patches_saved": patches_saved,
        "patches_rejected": patches_rejected,
        "done_path": str(done_path),
    }


def rebuild_global_manifest(output_dir: Path):
    """
    Build global patch_manifest.csv from all per-scene manifests.
    """
    per_scene_manifest_dir = output_dir / "manifests" / "per_scene"
    global_manifest_path = output_dir / "patch_manifest.csv"

    scene_manifest_files = sorted(per_scene_manifest_dir.glob("*_patch_manifest.csv"))

    all_rows = []

    for scene_csv in scene_manifest_files:
        with open(scene_csv, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                all_rows.append(row)

    atomic_write_csv(
        path=global_manifest_path,
        rows=all_rows,
        fieldnames=PATCH_MANIFEST_COLUMNS,
    )

    return global_manifest_path, all_rows


def write_summary(output_dir: Path, selected_scenes, process_results, manifest_rows, args):
    split_counts = {}
    scene_counts = {}

    for row in manifest_rows:
        split = row["split"]
        split_counts[split] = split_counts.get(split, 0) + 1

        scene_id = row["scene_id"]
        scene_counts[scene_id] = scene_counts.get(scene_id, 0) + 1

    status_counts = {}

    for r in process_results:
        status = r["status"]
        status_counts[status] = status_counts.get(status, 0) + 1

    summary = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "number_of_selected_scenes": len(selected_scenes),
        "number_of_patch_rows_in_manifest": len(manifest_rows),
        "status_counts_this_run": status_counts,
        "split_counts_in_manifest": split_counts,
        "patches_per_scene_in_manifest": scene_counts,
        "parameters": {
            "patch_size": args.patch_size,
            "stride": args.stride,
            "min_valid_fraction": args.min_valid_fraction,
            "expected_channels": args.expected_channels,
            "output_layout": args.output_layout,
            "train_frac": args.train_frac,
            "val_frac": args.val_frac,
            "max_files": args.max_files,
            "overwrite": args.overwrite,
            "max_abs_value": args.max_abs_value,
        },
        "resume_note": (
            "Each completed scene has a DONE json file in output/checkpoints. "
            "Rerunning the script skips scenes with DONE files unless --overwrite "
            "is used. If a Slurm job stops mid-scene, that scene has no DONE file, "
            "so partial files for that scene are removed and regenerated."
        ),
    }

    summary_path = args.output_dir / "patch_summary.json"
    atomic_write_text(summary_path, json.dumps(summary, indent=2))

    return summary_path


def main():
    parser = argparse.ArgumentParser(
        description="Create Prithvi-ready patches from TEMPO-6 feature maps."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "tempo6_bands",
        help="Directory containing *_tempo6.npy and *_valid_mask.npy files.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "prithvi_patches",
        help="Output directory for Prithvi-ready patches.",
    )

    parser.add_argument(
        "--patch-size",
        type=int,
        default=224,
        help="Patch height/width. Use 224 for Prithvi-style input.",
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=112,
        help="Sliding window stride. Default 112 gives 50 percent overlap for 224 patches.",
    )

    parser.add_argument(
        "--min-valid-fraction",
        type=float,
        default=0.10,
        help="Keep patches with at least this fraction of valid pixels.",
    )

    parser.add_argument(
        "--expected-channels",
        type=int,
        default=6,
        help="Expected number of TEMPO-6 channels.",
    )

    parser.add_argument(
        "--output-layout",
        type=str,
        choices=["CHW", "TCHW"],
        default="CHW",
        help="Patch array layout. CHW = 6xHxW. TCHW = 1x6xHxW.",
    )

    parser.add_argument(
        "--train-frac",
        type=float,
        default=0.70,
        help="Train split fraction. Split is assigned at scene level.",
    )

    parser.add_argument(
        "--val-frac",
        type=float,
        default=0.15,
        help="Validation split fraction. Test gets the remaining fraction.",
    )

    parser.add_argument(
        "--max-files",
        "--max-scenes",
        dest="max_files",
        type=int,
        default=None,
        help="Optional testing limit. Default means process all feature maps.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reprocess scenes even if DONE checkpoint exists.",
    )

    parser.add_argument(
        "--max-abs-value",
        type=float,
        default=1e30,
        help="Values with absolute value larger than this are treated as invalid.",
    )

    args = parser.parse_args()

    if args.patch_size <= 0:
        raise ValueError("--patch-size must be positive.")

    if args.stride <= 0:
        raise ValueError("--stride must be positive.")

    if not (0.0 <= args.min_valid_fraction <= 1.0):
        raise ValueError("--min-valid-fraction must be between 0 and 1.")

    if args.train_frac < 0 or args.val_frac < 0 or args.train_frac + args.val_frac > 1:
        raise ValueError("Invalid split fractions.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "patches_npy").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "masks_npy").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifests" / "per_scene").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    feature_files_all = find_feature_maps(args.input_dir)

    if not feature_files_all:
        raise FileNotFoundError(f"No *_tempo6.npy files found in {args.input_dir}")

    if args.max_files is None:
        feature_files = feature_files_all
    else:
        feature_files = feature_files_all[: args.max_files]

    print("[INFO] Creating Prithvi-ready patches", flush=True)
    print(f"[INFO] Input dir: {args.input_dir}", flush=True)
    print(f"[INFO] Output dir: {args.output_dir}", flush=True)
    print(f"[INFO] Feature maps found: {len(feature_files_all)}", flush=True)
    print(f"[INFO] Feature maps selected: {len(feature_files)}", flush=True)
    print(f"[INFO] Patch size: {args.patch_size}", flush=True)
    print(f"[INFO] Stride: {args.stride}", flush=True)
    print(f"[INFO] Min valid fraction: {args.min_valid_fraction}", flush=True)
    print(f"[INFO] Output layout: {args.output_layout}", flush=True)

    process_results = []

    for idx, feature_path in enumerate(feature_files, start=1):
        scene_id = get_scene_id_from_feature_path(feature_path)

        print(f"\n[{idx}/{len(feature_files)}] Scene: {scene_id}", flush=True)

        result = process_one_scene(
            feature_path=feature_path,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            patch_size=args.patch_size,
            stride=args.stride,
            min_valid_fraction=args.min_valid_fraction,
            expected_channels=args.expected_channels,
            output_layout=args.output_layout,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
            overwrite=args.overwrite,
            max_abs_value=args.max_abs_value,
        )

        process_results.append(result)

        print(f"  status: {result['status']}", flush=True)
        print(f"  patches saved: {result['patches_saved']}", flush=True)
        print(f"  patches rejected: {result['patches_rejected']}", flush=True)

    print("\n[INFO] Rebuilding global patch manifest...", flush=True)

    global_manifest_path, manifest_rows = rebuild_global_manifest(args.output_dir)

    summary_path = write_summary(
        output_dir=args.output_dir,
        selected_scenes=feature_files,
        process_results=process_results,
        manifest_rows=manifest_rows,
        args=args,
    )

    print("\n[OK] Prithvi-ready patch creation finished.", flush=True)
    print(f"[OK] Global manifest: {global_manifest_path}", flush=True)
    print(f"[OK] Summary JSON: {summary_path}", flush=True)
    print(f"[SUMMARY] Total patches in manifest: {len(manifest_rows)}", flush=True)

    split_counts = {}
    for row in manifest_rows:
        split_counts[row["split"]] = split_counts.get(row["split"], 0) + 1

    print(f"[SUMMARY] Split counts: {split_counts}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr, flush=True)
        sys.exit(1)
