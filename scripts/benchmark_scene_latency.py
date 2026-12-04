
#!/usr/bin/env python3
"""
Formal GPU latency benchmark for Pri_SF hierarchical inference.

Reuses from scripts/generate_heir_outputs.py:
    - TestPatchDataset
    - get_model

Uses the SAME model forward call:
    model(images, valid_mask=valid_masks_tensor, return_embed=False)

Measures:
    1. Per-batch forward latency
    2. Per-patch amortized latency
    3. Per-scene forward latency
    4. Mean / std across repeated measurements

Does NOT:
    - retrain any model
    - save prediction TIFF/PNG
    - modify existing checkpoints
    - perform context assignment
    - overwrite existing inference results

All outputs must be inside outputs/latency_benchmark/.
"""

from pathlib import Path
import argparse
import copy
import csv
import hashlib
import json
import statistics
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

# Reuse the original project's data loading and model initialization.
from generate_heir_outputs import (
    TestPatchDataset,
    get_model,
)


def resolve_path(path):
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def save_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_scene_list(path):
    path = resolve_path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, dtype={"scene_id": str})
        if "scene_id" not in df.columns:
            raise ValueError(
                "Scene-list CSV must contain a scene_id column."
            )
        ids = df["scene_id"].dropna().astype(str).tolist()
    else:
        ids = [
            line.strip()
            for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")
        ]

    return list(dict.fromkeys(ids))


def make_loader(scene_df, args, device):
    # Match the original generate_heir_outputs.py DataLoader.
    dataset = TestPatchDataset(
        dataframe=scene_df,
        patch_size=args.patch_size,
    )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=False,
    )


def forward_original(model, images, valid_masks):
    # Keep this identical to generate_heir_outputs.py.
    outputs = model(
        images,
        valid_mask=valid_masks,
        return_embed=False,
    )

    # Same output keys accessed by the original script.
    hierarchical_ids = outputs["hierarchical_ids"]
    hierarchical_confidence = outputs[
        "hierarchical_confidence"
    ]

    return hierarchical_ids, hierarchical_confidence


def warmup_model(model, scene_df, args, device):
    loader = make_loader(scene_df, args, device)

    first_batch = next(iter(loader))

    images = first_batch["image"].to(
        device, non_blocking=True
    )
    masks = first_batch["valid_mask"].to(
        device, non_blocking=True
    )

    synchronize(device)

    print(
        f"[WARMUP] {args.warmup_batches} forward passes",
        flush=True,
    )

    with torch.inference_mode():
        for _ in range(args.warmup_batches):
            result = forward_original(model, images, masks)
            synchronize(device)
            del result

    del images, masks, first_batch, loader

    synchronize(device)


def update_coverage(coverage, batch, patch_size):
    """
    Compute union of valid input pixels.
    This is outside the timed model forward.

    It allows checking spatial coverage across experiments.
    """
    height, width = coverage.shape

    masks = batch["valid_mask"].numpy()

    for i in range(len(masks)):
        r = int(batch["row_start"][i])
        c = int(batch["col_start"][i])

        used_h = min(patch_size, height - r)
        used_w = min(patch_size, width - c)

        if used_h <= 0 or used_w <= 0:
            continue

        if r < 0 or c < 0:
            raise ValueError(
                "Negative patch offsets are not supported."
            )

        coverage[
            r:r + used_h,
            c:c + used_w
        ] |= masks[i, :used_h, :used_w]


def benchmark_scene(
    scene_id,
    scene_df,
    model,
    device,
    args,
    batch_rows,
    patch_rows,
):
    scene_df = scene_df.reset_index(drop=True)

    first = scene_df.iloc[0]

    height = int(first["original_height"])
    width = int(first["original_width"])

    scene_repeat_rows = []

    coverage = np.zeros((height, width), dtype=bool)

    for repeat in range(1, args.repeats + 1):

        loader = make_loader(scene_df, args, device)

        batch_times_ms = []
        patch_count = 0

        with torch.inference_mode():

            for batch_index, batch in enumerate(
                loader, start=1
            ):
                # Transfer is excluded from forward latency.
                images = batch["image"].to(
                    device,
                    non_blocking=True,
                )
                masks = batch["valid_mask"].to(
                    device,
                    non_blocking=True,
                )

                # Wait for previous GPU work and data transfers.
                synchronize(device)

                start = time.perf_counter()

                # Identical forward to original hierarchical inference.
                result = forward_original(
                    model, images, masks
                )

                # Ensure the GPU has completed this forward.
                synchronize(device)

                end = time.perf_counter()

                batch_ms = (end - start) * 1000.0

                actual_batch_size = int(images.shape[0])
                patch_count += actual_batch_size

                batch_times_ms.append(batch_ms)

                amortized_patch_ms = (
                    batch_ms / actual_batch_size
                )

                batch_rows.append({
                    "scene_id": scene_id,
                    "repeat": repeat,
                    "batch_index": batch_index,
                    "patch_count": actual_batch_size,
                    "batch_forward_ms": batch_ms,
                    "amortized_per_patch_ms": amortized_patch_ms,
                })

                # Record every patch, preserving its exact identity.
                # With batch_size > 1 this is amortized latency.
                for patch_id in batch["patch_id"]:
                    patch_rows.append({
                        "scene_id": scene_id,
                        "repeat": repeat,
                        "patch_id": str(patch_id),
                        "batch_index": batch_index,
                        "actual_batch_size": actual_batch_size,
                        "amortized_patch_ms": amortized_patch_ms,
                        "timing_type": (
                            "individual_forward"
                            if actual_batch_size == 1
                            else "batch_amortized"
                        ),
                    })

                # Coverage is calculated only once.
                if repeat == 1:
                    update_coverage(
                        coverage,
                        batch,
                        args.patch_size,
                    )

                del result, images, masks

        synchronize(device)

        total_ms = float(sum(batch_times_ms))

        scene_repeat_rows.append({
            "scene_id": scene_id,
            "repeat": repeat,
            "patch_size": args.patch_size,
            "num_patches": patch_count,
            "num_batches": len(batch_times_ms),
            "scene_forward_ms": total_ms,
            "scene_forward_s": total_ms / 1000.0,
            "mean_batch_ms": statistics.mean(
                batch_times_ms
            ),
            "amortized_per_patch_ms": (
                total_ms / patch_count
            ),
        })

        print(
            f"[SCENE] {scene_id} "
            f"repeat={repeat}/{args.repeats} "
            f"patches={patch_count} "
            f"batches={len(batch_times_ms)} "
            f"forward={total_ms:.3f} ms "
            f"per_patch={total_ms / patch_count:.3f} ms",
            flush=True,
        )

        del loader

    valid_pixels = int(coverage.sum())
    total_pixels = int(height * width)

    coverage_hash = hashlib.sha256(
        np.packbits(coverage.ravel()).tobytes()
    ).hexdigest()

    for row in scene_repeat_rows:
        row["scene_height"] = height
        row["scene_width"] = width
        row["input_valid_union_pixels"] = valid_pixels
        row["input_valid_fraction"] = (
            valid_pixels / total_pixels
        )
        row["coverage_sha256"] = coverage_hash

    scene_times = [
        row["scene_forward_ms"]
        for row in scene_repeat_rows
    ]

    patch_times = [
        row["amortized_per_patch_ms"]
        for row in scene_repeat_rows
    ]

    scene_summary = {
        "scene_id": scene_id,
        "patch_size": args.patch_size,
        "num_patches": len(scene_df),
        "num_repeats": args.repeats,
        "scene_height": height,
        "scene_width": width,
        "input_valid_union_pixels": valid_pixels,
        "input_valid_fraction": valid_pixels / total_pixels,
        "coverage_sha256": coverage_hash,
        "mean_scene_forward_ms": statistics.mean(
            scene_times
        ),
        "std_scene_forward_ms": (
            statistics.stdev(scene_times)
            if len(scene_times) > 1 else 0.0
        ),
        "median_scene_forward_ms": statistics.median(
            scene_times
        ),
        "mean_amortized_patch_ms": statistics.mean(
            patch_times
        ),
    }

    return scene_repeat_rows, scene_summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-y", "--yaml", required=True
    )
    parser.add_argument(
        "--checkpoint", required=True
    )
    parser.add_argument(
        "--heir-checkpoint", required=True
    )

    parser.add_argument(
        "--manifest", default=None
    )
    parser.add_argument(
        "--parent-k", type=int, required=True
    )
    parser.add_argument(
        "--child-k", type=int, required=True
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        required=True,
        choices=[48, 96],
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
    )
    parser.add_argument(
        "--scene-list", default=None
    )
    parser.add_argument(
        "--max-scenes", type=int, default=None
    )

    parser.add_argument(
        "--batch-size", type=int, default=8
    )
    parser.add_argument(
        "--num-workers", type=int, default=4
    )
    parser.add_argument(
        "--warmup-batches", type=int, default=5
    )
    parser.add_argument(
        "--repeats", type=int, default=3
    )

    parser.add_argument(
        "--device", default="cuda"
    )
    parser.add_argument(
        "--output-dir", required=True
    )
    parser.add_argument(
        "--overwrite-benchmark",
        action="store_true",
    )

    args = parser.parse_args()

    if args.batch_size < 1 or args.repeats < 1:
        parser.error("batch-size and repeats must be >= 1")

    if args.warmup_batches < 0:
        parser.error("warmup-batches must be >= 0")

    device = torch.device(args.device)

    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Formal GPU benchmark requires a CUDA GPU. "
            "Run this script on a chip-gpu compute node."
        )

    output_dir = resolve_path(args.output_dir)

    # Protect original inference directories.
    allowed_root = (
        PROJECT_ROOT / "outputs" / "latency_benchmark"
    ).resolve()

    if not output_dir.is_relative_to(allowed_root):
        raise ValueError(
            "Benchmark output must be inside "
            "outputs/latency_benchmark/"
        )

    filenames = [
        "batch_latency.csv",
        "patch_latency.csv",
        "scene_latency_repeats.csv",
        "scene_latency_summary.csv",
        "experiment_summary.csv",
        "benchmark_metadata.json",
    ]

    if not args.overwrite_benchmark:
        existing = [
            name for name in filenames
            if (output_dir / name).exists()
        ]
        if existing:
            raise FileExistsError(
                "Benchmark results already exist: "
                + ", ".join(existing)
                + ". Choose another output directory or "
                  "use --overwrite-benchmark."
            )

    with open(resolve_path(args.yaml), "r") as f:
        config = yaml.safe_load(f)

    config = copy.deepcopy(config)

    # Set experiment-specific configuration in memory only.
    # The original YAML file is NOT modified.
    config["cluster"]["num_classes"] = args.parent_k
    config["cluster"]["heir"]["num_classes"] = args.child_k

    if args.manifest:
        manifest_path = resolve_path(args.manifest)
        config["data"]["manifest"] = str(manifest_path)
    else:
        manifest_path = resolve_path(
            config["data"]["manifest"]
        )

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    df = pd.read_csv(manifest_path)

    required_columns = {
        "scene_id", "split", "patch_npy", "mask_npy",
        "patch_id", "row_start", "col_start",
        "original_height", "original_width",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Manifest missing columns: {sorted(missing)}"
        )

    df["scene_id"] = df["scene_id"].astype(str)

    df = df[
        df["split"].astype(str) == args.split
    ].copy()

    if df.empty:
        raise RuntimeError(
            f"No patches found for split={args.split}"
        )

    available_ids = set(df["scene_id"].unique())

    if args.scene_list:
        scene_ids = read_scene_list(args.scene_list)

        missing_ids = [
            sid for sid in scene_ids
            if sid not in available_ids
        ]

        if missing_ids:
            raise ValueError(
                "Requested scenes missing from manifest: "
                + str(missing_ids[:10])
            )
    else:
        scene_ids = sorted(available_ids)

    if args.max_scenes is not None:
        scene_ids = scene_ids[:args.max_scenes]

    if not scene_ids:
        raise RuntimeError("No scenes selected.")

    print(f"[INFO] Manifest: {manifest_path}")
    print(f"[INFO] Split: {args.split}")
    print(f"[INFO] Scenes selected: {len(scene_ids)}")
    print(f"[INFO] Patch size: {args.patch_size}")
    print(f"[INFO] Parent K: {args.parent_k}")
    print(f"[INFO] Child K: {args.child_k}")
    print(f"[INFO] Batch size: {args.batch_size}")
    print(f"[INFO] Repeats: {args.repeats}")
    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Output: {output_dir}")

    # Reuse original model initialization.
    # No retraining or modification of checkpoint files.
    model = get_model(
        yml_conf=config,
        checkpoint_path=resolve_path(args.checkpoint),
        heir_checkpoint_path=resolve_path(
            args.heir_checkpoint
        ),
        device=device,
    )

    model.eval()

    first_scene_df = df[
        df["scene_id"] == scene_ids[0]
    ].copy()

    # Warm up before any formal measurements.
    warmup_model(model, first_scene_df, args, device)

    all_batch_rows = []
    all_patch_rows = []
    all_repeat_rows = []
    all_scene_summaries = []

    for index, scene_id in enumerate(scene_ids, start=1):

        print(
            f"\n[{index}/{len(scene_ids)}] "
            f"Benchmarking {scene_id}",
            flush=True,
        )

        scene_df = df[
            df["scene_id"] == scene_id
        ].copy()

        repeat_rows, scene_summary = benchmark_scene(
            scene_id=scene_id,
            scene_df=scene_df,
            model=model,
            device=device,
            args=args,
            batch_rows=all_batch_rows,
            patch_rows=all_patch_rows,
        )

        all_repeat_rows.extend(repeat_rows)
        all_scene_summaries.append(scene_summary)

    # Each scene receives equal weight in these statistics.
    scene_means = [
        row["mean_scene_forward_ms"]
        for row in all_scene_summaries
    ]

    experiment_summary = [{
        "num_scenes": len(all_scene_summaries),
        "patch_size": args.patch_size,
        "parent_k": args.parent_k,
        "child_k": args.child_k,
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "mean_scene_forward_ms": statistics.mean(
            scene_means
        ),
        "std_across_scenes_ms": (
            statistics.stdev(scene_means)
            if len(scene_means) > 1 else 0.0
        ),
        "median_scene_forward_ms": statistics.median(
            scene_means
        ),
        "mean_amortized_patch_ms": (
            sum(r["scene_forward_ms"]
                for r in all_repeat_rows)
            / sum(r["num_patches"]
                  for r in all_repeat_rows)
        ),
        "total_patches_per_repeat": sum(
            r["num_patches"]
            for r in all_repeat_rows
            if r["repeat"] == 1
        ),
        "gpu": torch.cuda.get_device_name(0),
    }]

    output_dir.mkdir(parents=True, exist_ok=True)

    save_csv(
        output_dir / "batch_latency.csv",
        all_batch_rows,
        list(all_batch_rows[0].keys()),
    )

    save_csv(
        output_dir / "patch_latency.csv",
        all_patch_rows,
        list(all_patch_rows[0].keys()),
    )

    save_csv(
        output_dir / "scene_latency_repeats.csv",
        all_repeat_rows,
        list(all_repeat_rows[0].keys()),
    )

    save_csv(
        output_dir / "scene_latency_summary.csv",
        all_scene_summaries,
        list(all_scene_summaries[0].keys()),
    )

    save_csv(
        output_dir / "experiment_summary.csv",
        experiment_summary,
        list(experiment_summary[0].keys()),
    )

    metadata = {
        "model": "PriSegfHeirIIC",
        "source_script": "scripts/generate_heir_outputs.py",
        "model_call": (
            "model(images, valid_mask=masks, "
            "return_embed=False)"
        ),
        "timing_scope": "GPU-synchronized model forward only",
        "timing_method": (
            "time.perf_counter + torch.cuda.synchronize"
        ),
        "excluded": [
            "model initialization",
            "data loading",
            "host-to-device transfer",
            "full-scene reconstruction",
            "TIFF/PNG writing",
            "context assignment",
        ],
        "per_patch_definition": (
            "batch_forward_time / actual_batch_size"
        ),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "yaml": str(resolve_path(args.yaml)),
        "manifest": str(manifest_path),
        "parent_checkpoint": str(
            resolve_path(args.checkpoint)
        ),
        "heir_checkpoint": str(
            resolve_path(args.heir_checkpoint)
        ),
        "arguments": vars(args),
        "scene_ids": scene_ids,
    }

    with open(
        output_dir / "benchmark_metadata.json", "w"
    ) as f:
        json.dump(metadata, f, indent=2, default=str)

    print("\n========== BENCHMARK COMPLETE ==========")
    print(f"Scenes: {len(scene_ids)}")
    print(
        "Mean scene forward latency: "
        f"{experiment_summary[0]['mean_scene_forward_ms']:.3f} ms"
    )
    print(
        "Std across scenes: "
        f"{experiment_summary[0]['std_across_scenes_ms']:.3f} ms"
    )
    print(
        "Amortized per-patch latency: "
        f"{experiment_summary[0]['mean_amortized_patch_ms']:.3f} ms"
    )
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
