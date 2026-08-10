#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import re
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def relpath(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def extract_date_from_scene(path):
    name = Path(path).name

    match = re.search(r"_(\d{8})T", name)

    if match is None:
        raise ValueError(
            f"Cannot extract YYYYMMDD date from filename: {name}"
        )

    return match.group(1)


def collect_hms_binary_files(kind):
    if kind == "smoke":
        roots = [
            PROJECT_ROOT / "data/hms_smoke_2024/binary",
            PROJECT_ROOT / "data/hms_smoke_2025/binary",
        ]
        suffix = "_smoke_binary.tif"

    elif kind == "fire":
        roots = [
            PROJECT_ROOT / "data/hms_fire_2024/binary",
            PROJECT_ROOT / "data/hms_fire_2025/binary",
        ]
        suffix = "_fire_binary.tif"

    else:
        raise ValueError(f"Unknown HMS kind: {kind}")

    date_to_file = {}

    for root in roots:
        if not root.exists():
            print(f"[WARN] HMS binary folder not found: {root}")
            continue

        for path in sorted(root.glob(f"*{suffix}")):
            date = path.name.replace(suffix, "")
            date_to_file[date] = path

    return date_to_file


def find_train_cluster_files(patch_size, k):
    cluster_dir = (
        PROJECT_ROOT
        / f"outputs/pri_segf_iic_ps{patch_size}_k{k}"
        / "train_heir_full_scenes"
    )

    pattern = (
        f"*_ps{patch_size}_train_hierarchical_clusters.tif.full_geo.tif"
    )

    files = sorted(cluster_dir.glob(pattern))

    return cluster_dir, files


def build_yaml(patch_size, k, kind, strict=False):
    cluster_dir, cluster_files = find_train_cluster_files(
        patch_size=patch_size,
        k=k,
    )

    if not cluster_files:
        raise FileNotFoundError(
            f"No train full_geo hierarchical cluster files found:\n"
            f"  folder: {cluster_dir}\n"
            f"  pattern: *_ps{patch_size}_train_hierarchical_clusters.tif.full_geo.tif"
        )

    hms_by_date = collect_hms_binary_files(kind)

    if not hms_by_date:
        raise FileNotFoundError(
            f"No HMS {kind} binary files found."
        )

    clust_gtiffs = []
    label_gtiffs = []
    pair_rows = []
    missing = []

    for cluster_path in cluster_files:
        date = extract_date_from_scene(cluster_path)

        hms_path = hms_by_date.get(date)

        if hms_path is None:
            missing.append(
                {
                    "date": date,
                    "cluster": relpath(cluster_path),
                }
            )
            continue

        clust_gtiffs.append(relpath(cluster_path))
        label_gtiffs.append(relpath(hms_path))

        pair_rows.append(
            {
                "date": date,
                "cluster_gtiff": relpath(cluster_path),
                "hms_binary": relpath(hms_path),
            }
        )

    if missing:
        print(
            f"[WARN] ps{patch_size} k{k} {kind}: "
            f"missing HMS binary masks for {len(missing)} train scenes"
        )

        for row in missing[:30]:
            print(f"  {row['date']}  {row['cluster']}")

        if len(missing) > 30:
            print(f"  ... {len(missing) - 30} more")

        if strict:
            raise RuntimeError(
                f"Missing HMS {kind} binary masks for {len(missing)} scenes."
            )

    if not clust_gtiffs:
        raise RuntimeError(
            f"No valid ps{patch_size} k{k} {kind} cluster/HMS pairs were created."
        )

    out_dir = (
        PROJECT_ROOT
        / "outputs/context_assign"
        / f"ps{patch_size}_k{k}_train_{kind}"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    yaml_path = (
        PROJECT_ROOT
        / "configs/context_assign"
        / f"zonal_ps{patch_size}_k{k}_train_{kind}.yaml"
    )

    yaml_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    yml = {
        "data": {
            "clust_gtiffs": clust_gtiffs,
            "label_gtiffs": [
                label_gtiffs
            ],
            "regrid": True,
            "multiclass": True,
            "zone_min": 0,
            "zone_max": 1,
            "min_thresh": 5,
        },
        "output": {
            "out_dir": relpath(out_dir),
            "class_name": kind,
        },
    }

    with open(yaml_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(
            yml,
            file,
            sort_keys=False,
            default_flow_style=False,
        )

    pair_csv = yaml_path.with_suffix(".pairs.csv")

    with open(pair_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "date",
                "cluster_gtiff",
                "hms_binary",
            ],
        )
        writer.writeheader()
        writer.writerows(pair_rows)

    print("=" * 80)
    print(f"[OK] ps{patch_size} k{k} {kind}")
    print(f"[OK] YAML: {relpath(yaml_path)}")
    print(f"[OK] Pair CSV: {relpath(pair_csv)}")
    print(f"[INFO] Train cluster files found: {len(cluster_files)}")
    print(f"[INFO] Matched pairs written: {len(clust_gtiffs)}")
    print(f"[INFO] Missing HMS masks: {len(missing)}")
    print("[INFO] Example pair:")
    print(f"  cluster: {clust_gtiffs[0]}")
    print(f"  HMS:     {label_gtiffs[0]}")

    return yaml_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate zonal_histogram YAML files by matching train split "
            "full_geo hierarchical cluster maps with HMS fire/smoke binary masks."
        )
    )

    parser.add_argument(
        "--k",
        type=int,
        default=50,
        help="Parent cluster number. Default: 50.",
    )

    parser.add_argument(
        "--patch-sizes",
        type=int,
        nargs="+",
        default=[
            48,
            96,
        ],
        help="Patch sizes to process. Default: 48 96.",
    )

    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any train scene does not have a matching HMS binary mask.",
    )

    args = parser.parse_args()

    outputs = []

    for patch_size in args.patch_sizes:
        for kind in [
            "smoke",
            "fire",
        ]:
            yaml_path = build_yaml(
                patch_size=patch_size,
                k=args.k,
                kind=kind,
                strict=args.strict,
            )
            outputs.append(yaml_path)

    print("=" * 80)
    print("[OK] Finished generating zonal histogram YAML files.")

    for path in outputs:
        print(f"  {relpath(path)}")


if __name__ == "__main__":
    main()
