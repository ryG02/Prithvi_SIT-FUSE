
#!/usr/bin/env python3
"""
Full in-memory hierarchical inference benchmark.

Directly reuses generate_heir_outputs.py:
    - get_model()
    - run_inference()

Measures:
    - Full inference time per scene
    - Amortized full inference time per patch
    - GPU-synchronized model forward time per batch
    - Amortized model forward time per patch

Includes data loading, GPU transfers, forward inference,
CPU transfers, stitching and full-scene reconstruction.

Excludes model initialization, TIFF/PNG writing,
context assignment and final evaluation.

One pass only. No warm-up or repeats.
"""

import argparse
import contextlib
import copy
import csv
import hashlib
import io
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from generate_heir_outputs import get_model, run_inference


ROOT = Path(__file__).resolve().parents[1]


def resolve_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def gpu_sync():
    torch.cuda.synchronize()


def write_csv(path, rows):
    if not rows:
        return

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values):
    return (
        statistics.mean(values),
        statistics.stdev(values)
        if len(values) > 1 else 0.0,
    )


class ForwardTimer:
    """
    Measure each call to the original model.forward()
    without changing the model's prediction logic.
    """

    def __init__(self, model):
        self.records = []
        self.start = None
        self.batch_size = None

        self.pre_handle = model.register_forward_pre_hook(
            self.before_forward
        )

        self.post_handle = model.register_forward_hook(
            self.after_forward
        )

    def before_forward(self, module, inputs):
        gpu_sync()

        self.batch_size = int(inputs[0].shape[0])
        self.start = time.perf_counter()

    def after_forward(self, module, inputs, output):
        gpu_sync()

        elapsed_ms = (
            time.perf_counter() - self.start
        ) * 1000.0

        self.records.append({
            "batch_size": self.batch_size,
            "forward_ms": elapsed_ms,
        })

    def clear(self):
        self.records.clear()

    def close(self):
        self.pre_handle.remove()
        self.post_handle.remove()


def benchmark_scene(
    scene_id,
    scene_df,
    model,
    args,
    device,
):
    scene_df = scene_df.reset_index(drop=True)

    patch_count = len(scene_df)

    parent_k = args.parent_k
    child_k = args.child_k

    num_hierarchical_clusters = parent_k * child_k

    # Attach forward timing hooks to the original model.
    timer = ForwardTimer(model)

    try:
        gpu_sync()

        scene_start = time.perf_counter()

        # Directly execute the original full inference routine.
        # Capture the original verbose batch logs in memory
        # so console output does not dominate the timing.
        with contextlib.redirect_stdout(io.StringIO()):
            (
                cluster_map,
                confidence_map,
                coverage_count,
            ) = run_inference(
                scene_dataframe=scene_df,
                model=model,
                device=device,
                patch_size=args.patch_size,
                num_hierarchical_clusters=num_hierarchical_clusters,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )

        gpu_sync()

        scene_end = time.perf_counter()

        full_scene_ms = (
            scene_end - scene_start
        ) * 1000.0

        forward_records = list(timer.records)

    finally:
        timer.close()

    if not forward_records:
        raise RuntimeError(
            f"No model forward calls recorded: {scene_id}"
        )

    counted_patches = sum(
        r["batch_size"]
        for r in forward_records
    )

    if counted_patches != patch_count:
        raise RuntimeError(
            f"Patch count mismatch in {scene_id}: "
            f"manifest={patch_count}, "
            f"forward={counted_patches}"
        )

    forward_total_ms = sum(
        r["forward_ms"]
        for r in forward_records
    )

    other_processing_ms = (
        full_scene_ms - forward_total_ms
    )

    # Actual coverage of the reconstructed prediction.
    coverage = coverage_count > 0

    valid_pixels = int(np.count_nonzero(coverage))
    height, width = coverage.shape

    coverage_hash = hashlib.sha256(
        np.packbits(coverage.ravel()).tobytes()
    ).hexdigest()

    batch_rows = []
    patch_rows = []

    offset = 0

    for batch_index, record in enumerate(
        forward_records, start=1
    ):
        batch_n = record["batch_size"]
        batch_ms = record["forward_ms"]

        amortized_forward_ms = batch_ms / batch_n
        amortized_full_ms = full_scene_ms / patch_count

        batch_rows.append({
            "scene_id": scene_id,
            "batch_index": batch_index,
            "batch_size": batch_n,
            "batch_forward_ms": batch_ms,
            "amortized_forward_ms_per_patch":
                amortized_forward_ms,
        })

        # Same ordering as original DataLoader:
        # shuffle=False, drop_last=False.
        batch_df = scene_df.iloc[
            offset:offset + batch_n
        ]

        for _, patch_row in batch_df.iterrows():
            patch_rows.append({
                "scene_id": scene_id,
                "patch_id": str(patch_row["patch_id"]),
                "row_start": int(patch_row["row_start"]),
                "col_start": int(patch_row["col_start"]),
                "batch_index": batch_index,
                "batch_size": batch_n,
                "amortized_forward_ms":
                    amortized_forward_ms,
                "amortized_full_inference_ms":
                    amortized_full_ms,
            })

        offset += batch_n

    summary = {
        "scene_id": scene_id,
        "patch_size": args.patch_size,
        "parent_k": parent_k,
        "child_k": child_k,
        "num_patches": patch_count,
        "num_batches": len(forward_records),
        "scene_height": height,
        "scene_width": width,
        "valid_output_pixels": valid_pixels,
        "valid_fraction": (
            valid_pixels / (height * width)
        ),
        "coverage_sha256": coverage_hash,
        "full_inference_ms": full_scene_ms,
        "model_forward_ms": forward_total_ms,
        "other_processing_ms": other_processing_ms,
        "amortized_full_ms_per_patch":
            full_scene_ms / patch_count,
        "amortized_forward_ms_per_patch":
            forward_total_ms / patch_count,
    }

    # The reconstructed arrays are not written to disk.
    del cluster_map
    del confidence_map
    del coverage_count
    del coverage

    return summary, batch_rows, patch_rows


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Full in-memory hierarchical inference "
            "latency benchmark without TIFF output."
        )
    )

    parser.add_argument("-y", "--yaml", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--heir-checkpoint", required=True)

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
        "--split", default="test"
    )
    parser.add_argument(
        "--batch-size", type=int, default=8
    )
    parser.add_argument(
        "--num-workers", type=int, default=4
    )
    parser.add_argument(
        "--max-scenes", type=int, default=None
    )
    parser.add_argument(
        "--output-dir", required=True
    )

    args = parser.parse_args()

    if args.batch_size < 1 or args.num_workers < 0:
        parser.error(
            "batch-size must be >= 1 and num-workers >= 0"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for this benchmark."
        )

    device = torch.device("cuda")

    output_dir = resolve_path(args.output_dir)

    # Prevent accidentally writing into original experiment dirs.
    allowed_root = resolve_path(
        "outputs/latency_benchmark/full_inference"
    )

    if not output_dir.is_relative_to(allowed_root):
        raise ValueError(
            "Output must be inside "
            "outputs/latency_benchmark/full_inference/"
        )

    filenames = [
        "scene_latency_summary.csv",
        "batch_latency.csv",
        "patch_latency.csv",
        "experiment_summary.csv",
        "benchmark_metadata.json",
    ]

    # Never silently overwrite existing benchmark results.
    existing = [
        name for name in filenames
        if (output_dir / name).exists()
    ]

    if existing:
        raise FileExistsError(
            f"Benchmark files already exist in {output_dir}. "
            "Use a new output directory."
        )

    with open(resolve_path(args.yaml), "r") as f:
        config = yaml.safe_load(f)

    config = copy.deepcopy(config)

    # Set the correct experiment configuration in memory.
    # Do not change the original YAML file.
    config["cluster"]["num_classes"] = args.parent_k
    config["cluster"]["heir"]["num_classes"] = args.child_k
    config["data"]["manifest"] = str(
        resolve_path(args.manifest)
    )

    df = pd.read_csv(resolve_path(args.manifest))

    required = {
        "scene_id",
        "split",
        "patch_id",
        "patch_npy",
        "mask_npy",
        "row_start",
        "col_start",
        "original_height",
        "original_width",
    }

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"Missing manifest columns: {sorted(missing)}"
        )

    df["scene_id"] = df["scene_id"].astype(str)

    test_df = df[
        df["split"].astype(str) == args.split
    ].copy()

    scene_ids = sorted(
        test_df["scene_id"].unique()
    )

    if args.max_scenes is not None:
        scene_ids = scene_ids[:args.max_scenes]

    if not scene_ids:
        raise RuntimeError(
            f"No scenes found in split={args.split}"
        )

    print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    print(f"[INFO] Scenes: {len(scene_ids)}")
    print(f"[INFO] Patch size: {args.patch_size}")
    print(f"[INFO] Parent K: {args.parent_k}")
    print(f"[INFO] Child K: {args.child_k}")
    print(f"[INFO] Batch size: {args.batch_size}")
    print("[INFO] Warm-up: none")
    print("[INFO] Repeats: 1")
    print("[INFO] Full inference: enabled")
    print("[INFO] TIFF/PNG output: disabled")

    # Exact original model initialization.
    model = get_model(
        yml_conf=config,
        checkpoint_path=resolve_path(args.checkpoint),
        heir_checkpoint_path=resolve_path(
            args.heir_checkpoint
        ),
        device=device,
    )

    model.eval()

    scene_rows = []
    all_batch_rows = []
    all_patch_rows = []

    for index, scene_id in enumerate(scene_ids, start=1):
        scene_df = test_df[
            test_df["scene_id"] == scene_id
        ].copy()

        summary, batch_rows, patch_rows = benchmark_scene(
            scene_id=scene_id,
            scene_df=scene_df,
            model=model,
            args=args,
            device=device,
        )

        scene_rows.append(summary)
        all_batch_rows.extend(batch_rows)
        all_patch_rows.extend(patch_rows)

        print(
            f"[{index}/{len(scene_ids)}] {scene_id} "
            f"patches={summary['num_patches']} "
            f"full={summary['full_inference_ms']:.3f} ms "
            f"forward={summary['model_forward_ms']:.3f} ms",
            flush=True,
        )

        # Keep the same between-scene CUDA cache policy
        # as the original hierarchical output script.
        torch.cuda.empty_cache()

    full_times = [
        r["full_inference_ms"] for r in scene_rows
    ]
    forward_times = [
        r["model_forward_ms"] for r in scene_rows
    ]

    full_mean, full_std = mean_std(full_times)
    forward_mean, forward_std = mean_std(forward_times)

    total_patches = sum(
        r["num_patches"] for r in scene_rows
    )

    experiment = [{
        "num_scenes": len(scene_rows),
        "total_patches": total_patches,
        "patch_size": args.patch_size,
        "parent_k": args.parent_k,
        "child_k": args.child_k,
        "batch_size": args.batch_size,
        "mean_full_inference_ms_per_scene": full_mean,
        "std_full_inference_ms_per_scene": full_std,
        "median_full_inference_ms_per_scene":
            statistics.median(full_times),
        "mean_forward_ms_per_scene": forward_mean,
        "std_forward_ms_per_scene": forward_std,
        "amortized_full_ms_per_patch":
            sum(full_times) / total_patches,
        "amortized_forward_ms_per_patch":
            sum(forward_times) / total_patches,
        "gpu": torch.cuda.get_device_name(0),
    }]

    output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        output_dir / "scene_latency_summary.csv",
        scene_rows,
    )
    write_csv(
        output_dir / "batch_latency.csv",
        all_batch_rows,
    )
    write_csv(
        output_dir / "patch_latency.csv",
        all_patch_rows,
    )
    write_csv(
        output_dir / "experiment_summary.csv",
        experiment,
    )

    metadata = {
        "source": "generate_heir_outputs.py",
        "reused_functions": [
            "get_model",
            "run_inference",
        ],
        "timing": (
            "time.perf_counter with CUDA synchronization"
        ),
        "full_inference_definition": (
            "DataLoader construction, patch reading, "
            "CPU-to-GPU transfer, model forward, "
            "GPU-to-CPU transfer, patch stitching, "
            "and full-scene reconstruction"
        ),
        "excluded": [
            "checkpoint loading",
            "TIFF/PNG saving",
            "context assignment",
            "contour/fill",
            "ADP evaluation",
        ],
        "per_patch_definition": (
            "Amortized timing; batch or scene time "
            "divided by number of patches"
        ),
        "warmup": 0,
        "repeats": 1,
        "gpu": torch.cuda.get_device_name(0),
        "pytorch_version": torch.__version__,
        "yaml": str(resolve_path(args.yaml)),
        "manifest": str(resolve_path(args.manifest)),
        "parent_checkpoint": str(
            resolve_path(args.checkpoint)
        ),
        "heir_checkpoint": str(
            resolve_path(args.heir_checkpoint)
        ),
        "scene_ids": scene_ids,
        "arguments": vars(args),
    }

    with open(
        output_dir / "benchmark_metadata.json", "w"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
            default=str,
        )

    print("\n========== FULL INFERENCE COMPLETE ==========")
    print(f"Scenes: {len(scene_rows)}")
    print(
        f"Mean full inference/scene: "
        f"{full_mean:.3f} ms"
    )
    print(
        f"Std across scenes: "
        f"{full_std:.3f} ms"
    )
    print(
        "Amortized full inference/patch: "
        f"{experiment[0]['amortized_full_ms_per_patch']:.3f} ms"
    )
    print(
        f"Mean model forward/scene: "
        f"{forward_mean:.3f} ms"
    )
    print(f"Saved: {output_dir}")


if __name__ == "__main__":
    main()
