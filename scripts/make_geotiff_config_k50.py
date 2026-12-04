#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv

import pandas as pd
import yaml
import rasterio
from rasterio.transform import Affine


PROJECT_ROOT = Path(__file__).resolve().parents[1]


RUNS = {
    "ps48": {
        "patch_size": 48,
        "manifest": PROJECT_ROOT / "data/prithvi_patches_48_test/patch_manifest.csv",
        "output_root": PROJECT_ROOT / "outputs/pri_segf_iic_ps48_k50",
        "yaml_out": PROJECT_ROOT / "configs/geotiff_heir_k50_ps48_all_splits.yaml",
    },
    "ps96": {
        "patch_size": 96,
        "manifest": PROJECT_ROOT / "data/prithvi_patches_96/patch_manifest.csv",
        "output_root": PROJECT_ROOT / "outputs/pri_segf_iic_ps96_k50",
        "yaml_out": PROJECT_ROOT / "configs/geotiff_heir_k50_ps96_all_splits.yaml",
    },
}


DEFAULT_REFERENCE_ROOTS = [
    PROJECT_ROOT / "data/tempo6_bands",
    PROJECT_ROOT / "data/raw_tempo_l1b",
]


def relpath(path):
    path = Path(path).resolve()

    try:
        return str(path.relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def is_reference_candidate(path):
    if not path.is_file():
        return False

    if path.suffix.lower() not in [".tif", ".tiff"]:
        return False

    name = path.name.lower()

    blocked_terms = [
        "cluster",
        "confidence",
        "valid_mask",
        "coverage",
        "probabilities",
        "full_geo",
        "hierarchical",
        "scene_results",
        "smoke",
        "fire",
        "union",
        "fullcolor",
    ]

    for term in blocked_terms:
        if term in name:
            return False

    return True


def get_raster_info(path):
    try:
        with rasterio.open(path) as src:
            return {
                "height": src.height,
                "width": src.width,
                "crs": src.crs,
                "transform": src.transform,
                "bounds": src.bounds,
            }
    except Exception:
        return None


def has_valid_geo(info):
    if info is None:
        return False

    if info["crs"] is None:
        return False

    if info["transform"] == Affine.identity():
        return False

    return True


def collect_reference_candidates(reference_roots):
    candidates = []

    for root in reference_roots:
        root = Path(root)

        if not root.exists():
            print(f"[WARN] Reference root does not exist: {root}")
            continue

        for pattern in ["*.tif", "*.tiff", "*.TIF", "*.TIFF"]:
            for path in root.rglob(pattern):
                if is_reference_candidate(path):
                    candidates.append(path)

    return sorted(set(candidates))


def find_reference(scene_id, cluster_path, reference_candidates):
    cluster_info = get_raster_info(cluster_path)

    scored = []

    for candidate in reference_candidates:
        if scene_id not in candidate.name:
            continue

        ref_info = get_raster_info(candidate)

        if not has_valid_geo(ref_info):
            continue

        score = 0

        if candidate.name.startswith(scene_id):
            score += 10000

        if candidate.stem == scene_id:
            score += 5000

        if scene_id in candidate.name:
            score += 1000

        if cluster_info is not None:
            same_shape = (
                ref_info["height"] == cluster_info["height"]
                and ref_info["width"] == cluster_info["width"]
            )

            if same_shape:
                score += 3000
            else:
                score -= 2000

        candidate_text = str(candidate)

        if "/data/tempo6_bands/" in candidate_text:
            score += 500

        if "/data/raw_tempo_l1b/" in candidate_text:
            score += 100

        score -= len(candidate_text) / 10000.0

        scored.append(
            {
                "path": candidate,
                "score": score,
                "ref_info": ref_info,
                "cluster_info": cluster_info,
            }
        )

    if not scored:
        return None, cluster_info, None

    scored = sorted(
        scored,
        key=lambda item: item["score"],
        reverse=True,
    )

    best = scored[0]

    return best["path"], cluster_info, best["ref_info"]


def clean_hierarchical_cluster_file(path):
    name = path.name.lower()

    if not path.is_file():
        return False

    if not name.endswith(".tif"):
        return False

    if "hierarchical_clusters" not in name:
        return False

    if "full_geo" in name:
        return False

    if "fullcolor" in name:
        return False

    if "confidence" in name:
        return False

    if "valid_mask" in name:
        return False

    if "coverage" in name:
        return False

    return True


def find_cluster_file_for_scene(output_root, scene_id, patch_size, split):
    output_root = Path(output_root)

    candidates = []

    # Preferred exact split pattern.
    exact_patterns = [
        f"**/{scene_id}_ps{patch_size}_{split}_hierarchical_clusters.tif",
        f"**/{scene_id}_ps{patch_size}_test_hierarchical_clusters.tif",
        f"**/{scene_id}*_ps{patch_size}*hierarchical_clusters.tif",
    ]

    for pattern in exact_patterns:
        for path in output_root.glob(pattern):
            if clean_hierarchical_cluster_file(path):
                candidates.append(path)

    candidates = sorted(set(candidates))

    if not candidates:
        return None

    def score(path):
        text = str(path)
        name = path.name

        value = 0

        if f"_ps{patch_size}_{split}_hierarchical_clusters.tif" in name:
            value += 10000

        if f"/{split}_heir_full_scenes/" in text:
            value += 5000

        if f"/test_heir_full_scenes/" in text and split == "test":
            value += 4000

        if name.startswith(scene_id):
            value += 1000

        value -= len(text) / 10000.0

        return value

    candidates = sorted(
        candidates,
        key=score,
        reverse=True,
    )

    return candidates[0]


def read_scene_split_table(manifest_path, splits):
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    df = pd.read_csv(manifest_path)

    required_columns = [
        "scene_id",
        "split",
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing column {column} in manifest: {manifest_path}"
            )

    df["scene_id"] = df["scene_id"].astype(str)
    df["split"] = df["split"].astype(str)

    if splits is not None:
        df = df[df["split"].isin(splits)].copy()

    scene_table = (
        df[["split", "scene_id"]]
        .drop_duplicates()
        .sort_values(["split", "scene_id"])
        .reset_index(drop=True)
    )

    return scene_table


def build_yaml_for_run(
    run_name,
    run_conf,
    reference_candidates,
    splits,
    strict,
):
    patch_size = int(run_conf["patch_size"])
    manifest_path = Path(run_conf["manifest"])
    output_root = Path(run_conf["output_root"])
    yaml_out = Path(run_conf["yaml_out"])

    scene_table = read_scene_split_table(
        manifest_path=manifest_path,
        splits=splits,
    )

    cluster_fnames = []
    gtiff_data = []
    pair_rows = []
    missing_cluster = []
    missing_reference = []
    shape_warnings = []

    for _, row in scene_table.iterrows():
        split = str(row["split"])
        scene_id = str(row["scene_id"])

        cluster_path = find_cluster_file_for_scene(
            output_root=output_root,
            scene_id=scene_id,
            patch_size=patch_size,
            split=split,
        )

        if cluster_path is None:
            missing_cluster.append(
                {
                    "split": split,
                    "scene_id": scene_id,
                }
            )
            continue

        ref_path, cluster_info, ref_info = find_reference(
            scene_id=scene_id,
            cluster_path=cluster_path,
            reference_candidates=reference_candidates,
        )

        if ref_path is None:
            missing_reference.append(
                {
                    "split": split,
                    "scene_id": scene_id,
                    "cluster": relpath(cluster_path),
                }
            )
            continue

        same_shape = "unknown"

        if cluster_info is not None and ref_info is not None:
            same_shape_bool = (
                cluster_info["height"] == ref_info["height"]
                and cluster_info["width"] == ref_info["width"]
            )

            same_shape = str(same_shape_bool)

            if not same_shape_bool:
                shape_warnings.append(
                    {
                        "split": split,
                        "scene_id": scene_id,
                        "cluster_shape": f"{cluster_info['height']}x{cluster_info['width']}",
                        "reference_shape": f"{ref_info['height']}x{ref_info['width']}",
                    }
                )

        cluster_fnames.append(
            relpath(cluster_path)
        )

        gtiff_data.append(
            relpath(ref_path)
        )

        pair_rows.append(
            {
                "split": split,
                "scene_id": scene_id,
                "cluster": relpath(cluster_path),
                "reference_gtiff": relpath(ref_path),
                "same_shape": same_shape,
            }
        )

    if missing_cluster:
        print(f"[WARN] {run_name}: missing hierarchical cluster files: {len(missing_cluster)}")
        for item in missing_cluster[:30]:
            print(f"  {item['split']}  {item['scene_id']}")
        if len(missing_cluster) > 30:
            print(f"  ... {len(missing_cluster) - 30} more")

    if missing_reference:
        print(f"[WARN] {run_name}: missing reference GeoTIFFs: {len(missing_reference)}")
        for item in missing_reference[:30]:
            print(f"  {item['split']}  {item['scene_id']}")
        if len(missing_reference) > 30:
            print(f"  ... {len(missing_reference) - 30} more")

    if shape_warnings:
        print(f"[WARN] {run_name}: shape mismatches: {len(shape_warnings)}")
        for item in shape_warnings[:20]:
            print(
                f"  {item['split']} {item['scene_id']}: "
                f"cluster={item['cluster_shape']}, "
                f"reference={item['reference_shape']}"
            )

    if strict and (missing_cluster or missing_reference):
        raise RuntimeError(
            f"{run_name}: strict mode failed. "
            f"missing_cluster={len(missing_cluster)}, "
            f"missing_reference={len(missing_reference)}"
        )

    if not cluster_fnames:
        raise RuntimeError(
            f"{run_name}: no valid cluster/reference pairs were created."
        )

    yml = {
        "gen_from_geotiffs": False,
        "data": {
            "clust_reader_type": "gtiff",
            "reader_kwargs": {},
            "cluster_fnames": cluster_fnames,
            "gtiff_data": gtiff_data,
            "create_separate": False,
            "subset_inds": [],
        },
        "context": {
            "apply_context": False,
            "generate_union": False,
            "clusters": [],
            "name": "none",
            "compare_truth": False,
            "background_class": 0,
        },
    }

    yaml_out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(yaml_out, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            yml,
            file,
            sort_keys=False,
            default_flow_style=False,
        )

    pair_csv = yaml_out.with_suffix(".pairs.csv")

    with open(pair_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "scene_id",
                "cluster",
                "reference_gtiff",
                "same_shape",
            ],
        )

        writer.writeheader()
        writer.writerows(pair_rows)

    print("=" * 80)
    print(f"[OK] Run: {run_name}")
    print(f"[OK] YAML: {relpath(yaml_out)}")
    print(f"[OK] Pair CSV: {relpath(pair_csv)}")
    print(f"[INFO] Manifest scenes requested: {len(scene_table)}")
    print(f"[INFO] Matched pairs written: {len(cluster_fnames)}")
    print(f"[INFO] Missing cluster files: {len(missing_cluster)}")
    print(f"[INFO] Missing reference GeoTIFFs: {len(missing_reference)}")
    print(f"[INFO] Shape warnings: {len(shape_warnings)}")

    split_counts = {}

    for item in pair_rows:
        split_counts[item["split"]] = split_counts.get(item["split"], 0) + 1

    print("[INFO] Matched pairs by split:")
    for split, count in sorted(split_counts.items()):
        print(f"  {split}: {count}")

    print("[INFO] Example pair:")
    print(f"  cluster: {cluster_fnames[0]}")
    print(f"  gtiff:   {gtiff_data[0]}")
    print("[INFO] Example output:")
    print(f"  {cluster_fnames[0]}.full_geo.tif")

    return yaml_out


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate YAML configs for adding full geo information "
            "to K=50 hierarchical cluster maps for train/val/test splits."
        )
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        default=[
            "train",
            "val",
            "test",
        ],
        help=(
            "Splits to include. Default: train val test."
        ),
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Fail if any scene is missing cluster output or reference GeoTIFF."
        ),
    )

    parser.add_argument(
        "--reference-root",
        action="append",
        default=None,
        help=(
            "Optional reference GeoTIFF root. Can be provided multiple times. "
            "Default: data/tempo6_bands and data/raw_tempo_l1b."
        ),
    )

    args = parser.parse_args()

    if args.reference_root:
        reference_roots = [
            Path(path)
            if Path(path).is_absolute()
            else PROJECT_ROOT / path
            for path in args.reference_root
        ]
    else:
        reference_roots = DEFAULT_REFERENCE_ROOTS

    print(f"[INFO] Project root: {PROJECT_ROOT}")

    print("[INFO] Splits:")
    for split in args.splits:
        print(f"  {split}")

    print("[INFO] Reference roots:")
    for root in reference_roots:
        print(f"  {root}")

    reference_candidates = collect_reference_candidates(
        reference_roots=reference_roots,
    )

    print(f"[INFO] Reference candidates found: {len(reference_candidates)}")

    if not reference_candidates:
        raise RuntimeError(
            "No reference GeoTIFF candidates found."
        )

    outputs = []

    for run_name, run_conf in RUNS.items():
        yaml_path = build_yaml_for_run(
            run_name=run_name,
            run_conf=run_conf,
            reference_candidates=reference_candidates,
            splits=args.splits,
            strict=args.strict,
        )

        outputs.append(yaml_path)

    print("=" * 80)
    print("[OK] Finished all-split YAML generation.")

    for path in outputs:
        print(f"  {relpath(path)}")


if __name__ == "__main__":
    main()
