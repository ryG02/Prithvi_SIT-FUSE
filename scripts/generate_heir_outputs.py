#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import sys
import time

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
import torch
import yaml

from torch.utils.data import (
    DataLoader,
    Dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "scripts"),
)

sys.path.insert(
    0,
    str(PROJECT_ROOT / "repos/SIT_FUSE/SIT_FUSE/src"),
)


class TestPatchDataset(Dataset):

    def __init__(
        self,
        dataframe,
        patch_size,
    ):

        self.dataframe = (
            dataframe
            .reset_index(drop=True)
        )

        self.patch_size = patch_size

    def __len__(self):

        return len(
            self.dataframe
        )

    @staticmethod
    def resolve_path(path_value):

        path = Path(
            str(path_value)
        )

        if not path.is_absolute():

            path = (
                PROJECT_ROOT
                / path
            )

        return path

    def __getitem__(self, index):

        row = self.dataframe.iloc[
            index
        ]

        patch_path = self.resolve_path(
            row["patch_npy"]
        )

        mask_path = self.resolve_path(
            row["mask_npy"]
        )

        patch = np.load(
            patch_path
        ).astype(
            np.float32
        )

        valid_mask = np.load(
            mask_path
        ).astype(bool)

        expected_patch_shape = (
            6,
            self.patch_size,
            self.patch_size,
        )

        expected_mask_shape = (
            self.patch_size,
            self.patch_size,
        )

        if patch.shape != expected_patch_shape:

            raise ValueError(
                f"Expected patch shape "
                f"{expected_patch_shape}, "
                f"got {patch.shape}: "
                f"{patch_path}"
            )

        if valid_mask.shape != expected_mask_shape:

            raise ValueError(
                f"Expected mask shape "
                f"{expected_mask_shape}, "
                f"got {valid_mask.shape}: "
                f"{mask_path}"
            )

        patch[
            :,
            ~valid_mask,
        ] = 0.0

        patch = torch.from_numpy(
            patch
        ).unsqueeze(1)

        return {
            "image": patch,

            "valid_mask": (
                torch.from_numpy(
                    valid_mask
                )
            ),

            "patch_id": str(
                row["patch_id"]
            ),

            "scene_id": str(
                row["scene_id"]
            ),

            "row_start": int(
                row["row_start"]
            ),

            "col_start": int(
                row["col_start"]
            ),

            "original_height": int(
                row["original_height"]
            ),

            "original_width": int(
                row["original_width"]
            ),
        }


# Model
def get_model(
    yml_conf,
    checkpoint_path,
    heir_checkpoint_path,
    device,
):

    from models.deep_cluster.pri_segf_heir_iic import (
        PriSegfHeirIIC,
    )

    checkpoint_path = Path(
        checkpoint_path
    )

    if not checkpoint_path.is_absolute():

        checkpoint_path = (
            PROJECT_ROOT
            / checkpoint_path
        )

    heir_checkpoint_path = Path(
        heir_checkpoint_path
    )

    if not heir_checkpoint_path.is_absolute():

        heir_checkpoint_path = (
            PROJECT_ROOT
            / heir_checkpoint_path
        )

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Parent checkpoint not found: "
            f"{checkpoint_path}"
        )

    if not heir_checkpoint_path.exists():

        raise FileNotFoundError(
            f"Hierarchical checkpoint not found: "
            f"{heir_checkpoint_path}"
        )

    print(
        f"[INFO] Loading parent checkpoint: "
        f"{checkpoint_path}"
    )

    print(
        f"[INFO] Loading hierarchical checkpoint: "
        f"{heir_checkpoint_path}"
    )

    # Override YAML parent checkpoint with command-line checkpoint.
    yml_conf[
        "cluster"
    ][
        "heir"
    ][
        "parent"
    ][
        "checkpoint"
    ] = str(
        checkpoint_path
    )

    model = PriSegfHeirIIC(
        yml_conf=yml_conf,
        clust_tree_ckpt=str(
            heir_checkpoint_path
        ),
    )

    model.to(
        device
    )

    model.eval()

    print(
        f"[INFO] Parent K: "
        f"{model.parent_num_classes}"
    )

    print(
        f"[INFO] Child K: "
        f"{model.num_classes}"
    )

    print(
        f"[INFO] Hierarchical K: "
        f"{model.parent_num_classes * model.num_classes}"
    )

    print(
        f"[INFO] Trained child heads: "
        f"{len(model.child_heads)}"
    )

    if len(model.child_heads) > 0:

        print(
            "[INFO] First child-head parent IDs:"
        )

        for key in sorted(
            model.child_heads.keys(),
            key=lambda item: int(item),
        )[:20]:

            print(
                f"  parent {key}"
            )

    return model


# Inference
def run_inference(
    scene_dataframe,
    model,
    device,
    patch_size,
    num_hierarchical_clusters,
    batch_size,
    num_workers,
):

    dataset = TestPatchDataset(
        dataframe=scene_dataframe,
        patch_size=patch_size,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(
            device.type == "cuda"
        ),
        persistent_workers=(
            num_workers > 0
        ),
        drop_last=False,
    )

    first_row = (
        scene_dataframe
        .iloc[0]
    )

    scene_height = int(
        first_row[
            "original_height"
        ]
    )

    scene_width = int(
        first_row[
            "original_width"
        ]
    )

    score_sum = np.zeros(
        (
            num_hierarchical_clusters,
            scene_height,
            scene_width,
        ),
        dtype=np.float32,
    )

    coverage_count = np.zeros(
        (
            scene_height,
            scene_width,
        ),
        dtype=np.float32,
    )

    inference_times = []

    with torch.inference_mode():

        for batch_index, batch in enumerate(
            data_loader,
            start=1,
        ):

            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )

            valid_masks_tensor = batch[
                "valid_mask"
            ].to(
                device,
                non_blocking=True,
            )

            start_time = time.time()

            outputs = model(
                images,
                valid_mask=valid_masks_tensor,
                return_embed=False,
            )

            hierarchical_ids = outputs[
                "hierarchical_ids"
            ]

            hierarchical_confidence = outputs[
                "hierarchical_confidence"
            ]

            end_time = time.time()

            inference_times.append(
                end_time - start_time
            )

            hierarchical_ids = (
                hierarchical_ids
                .detach()
                .cpu()
                .numpy()
                .astype(np.int32)
            )

            hierarchical_confidence = (
                hierarchical_confidence
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            valid_masks = (
                batch[
                    "valid_mask"
                ]
                .cpu()
                .numpy()
                .astype(bool)
            )

            batch_size_actual = (
                images.shape[0]
            )

            for sample_index in range(
                batch_size_actual
            ):

                row_start = int(
                    batch[
                        "row_start"
                    ][
                        sample_index
                    ]
                )

                col_start = int(
                    batch[
                        "col_start"
                    ][
                        sample_index
                    ]
                )

                row_end = min(
                    row_start
                    + patch_size,
                    scene_height,
                )

                col_end = min(
                    col_start
                    + patch_size,
                    scene_width,
                )

                used_height = (
                    row_end
                    - row_start
                )

                used_width = (
                    col_end
                    - col_start
                )

                if (
                    used_height <= 0
                    or used_width <= 0
                ):

                    continue

                patch_ids = (
                    hierarchical_ids[
                        sample_index,
                        :used_height,
                        :used_width,
                    ]
                )

                patch_confidence = (
                    hierarchical_confidence[
                        sample_index,
                        :used_height,
                        :used_width,
                    ]
                )

                patch_valid_mask = (
                    valid_masks[
                        sample_index,
                        :used_height,
                        :used_width,
                    ]
                )

                valid_pixels = (
                    patch_valid_mask
                    & (patch_ids >= 0)
                    & (patch_ids < num_hierarchical_clusters)
                )

                if not np.any(
                    valid_pixels
                ):

                    continue

                scene_rows = (
                    np.arange(
                        row_start,
                        row_end,
                    )[
                        :,
                        None,
                    ]
                    * np.ones(
                        (
                            used_height,
                            used_width,
                        ),
                        dtype=np.int32,
                    )
                )

                scene_cols = (
                    np.ones(
                        (
                            used_height,
                            used_width,
                        ),
                        dtype=np.int32,
                    )
                    * np.arange(
                        col_start,
                        col_end,
                    )[
                        None,
                        :
                    ]
                )

                flat_labels = patch_ids[
                    valid_pixels
                ]

                flat_rows = scene_rows[
                    valid_pixels
                ].astype(
                    np.int32
                )

                flat_cols = scene_cols[
                    valid_pixels
                ].astype(
                    np.int32
                )

                flat_scores = patch_confidence[
                    valid_pixels
                ].astype(
                    np.float32
                )

                # Add confidence score to the corresponding hierarchical label.
                np.add.at(
                    score_sum,
                    (
                        flat_labels,
                        flat_rows,
                        flat_cols,
                    ),
                    flat_scores,
                )

                coverage_count[
                    row_start:row_end,
                    col_start:col_end,
                ] += (
                    valid_pixels
                    .astype(np.float32)
                )

            print(
                f"[INFO] Batch "
                f"{batch_index}/"
                f"{len(data_loader)} "
                f"finished.",
                flush=True,
            )

    covered = (
        coverage_count > 0
    )

    hierarchical_cluster_map = np.full(
        (
            scene_height,
            scene_width,
        ),
        -1,
        dtype=np.int32,
    )

    hierarchical_confidence_map = np.full(
        (
            scene_height,
            scene_width,
        ),
        np.nan,
        dtype=np.float32,
    )

    if np.any(
        covered
    ):

        best_score = np.max(
            score_sum[
                :,
                covered,
            ],
            axis=0,
        )

        best_label = np.argmax(
            score_sum[
                :,
                covered,
            ],
            axis=0,
        ).astype(
            np.int32
        )

        hierarchical_cluster_map[
            covered
        ] = best_label

        hierarchical_confidence_map[
            covered
        ] = (
            best_score
            / coverage_count[
                covered
            ]
        ).astype(
            np.float32
        )

    average_inference_time = (
        float(
            np.mean(
                inference_times
            )
        )
        if inference_times
        else 0.0
    )

    print(
        f"[INFO] Average batch inference "
        f"time: "
        f"{average_inference_time:.4f} s"
    )

    return (
        hierarchical_cluster_map,
        hierarchical_confidence_map,
        coverage_count,
    )


# TIFF output
def save_scene_tiffs(
    scene_id,
    hierarchical_cluster_map,
    hierarchical_confidence_map,
    coverage_count,
    output_dir,
    patch_size,
    split_name,
):

    basename = (
        f"{scene_id}"
        f"_ps{patch_size}"
        f"_{split_name}"
    )

    valid_mask = (
        coverage_count > 0
    )

    hierarchical_cluster_tif = (
        hierarchical_cluster_map
        .astype(np.int32)
    )

    hierarchical_confidence_tif = np.where(
        valid_mask,
        hierarchical_confidence_map,
        -1.0,
    ).astype(
        np.float32
    )

    valid_mask_tif = (
        valid_mask
        .astype(np.uint8)
    )

    coverage_tif = np.clip(
        np.rint(
            coverage_count
        ),
        0,
        np.iinfo(
            np.uint16
        ).max,
    ).astype(
        np.uint16
    )

    hierarchical_cluster_path = (
        output_dir
        / f"{basename}_hierarchical_clusters.tif"
    )

    hierarchical_confidence_path = (
        output_dir
        / f"{basename}_hierarchical_confidence.tif"
    )

    valid_mask_path = (
        output_dir
        / f"{basename}_valid_mask.tif"
    )

    coverage_path = (
        output_dir
        / f"{basename}_coverage_count.tif"
    )

    tifffile.imwrite(
        hierarchical_cluster_path,
        hierarchical_cluster_tif,
        metadata={
            "axes": "YX",
            "nodata": -1,
        },
    )

    tifffile.imwrite(
        hierarchical_confidence_path,
        hierarchical_confidence_tif,
        metadata={
            "axes": "YX",
            "nodata": -1.0,
        },
    )

    tifffile.imwrite(
        valid_mask_path,
        valid_mask_tif,
        metadata={
            "axes": "YX",
        },
    )

    tifffile.imwrite(
        coverage_path,
        coverage_tif,
        metadata={
            "axes": "YX",
        },
    )

    print(
        f"[OK] Saved TIFF outputs:"
    )

    print(
        f"  {hierarchical_cluster_path}"
    )

    print(
        f"  {hierarchical_confidence_path}"
    )

    print(
        f"  {valid_mask_path}"
    )

    print(
        f"  {coverage_path}"
    )


# Reconstruct and save full scene
def plot_clusters(
    scene_id,
    hierarchical_cluster_map,
    hierarchical_confidence_map,
    coverage_count,
    output_dir,
    patch_size,
    num_hierarchical_clusters,
    split_name,
):

    basename = (
        f"{scene_id}"
        f"_ps{patch_size}"
        f"_{split_name}"
    )

    save_scene_tiffs(
        scene_id=scene_id,
        hierarchical_cluster_map=hierarchical_cluster_map,
        hierarchical_confidence_map=hierarchical_confidence_map,
        coverage_count=coverage_count,
        output_dir=output_dir,
        patch_size=patch_size,
        split_name=split_name,
    )

    split_title = split_name.upper()

    # Hierarchical cluster PNG
    cluster_figure_data = (
        np.ma.masked_where(
            hierarchical_cluster_map < 0,
            hierarchical_cluster_map,
        )
    )

    figure, axis = plt.subplots(
        figsize=(9, 7)
    )

    image = axis.imshow(
        cluster_figure_data,
        cmap=plt.get_cmap(
            "turbo",
            min(
                num_hierarchical_clusters,
                256,
            ),
        ),
        vmin=0,
        vmax=num_hierarchical_clusters - 1,
        interpolation="nearest",
    )

    axis.set_title(
        f"{scene_id}\n"
        f"{split_title} Hierarchical Clusters "
        f"(Patch Size {patch_size})"
    )

    axis.set_xlabel(
        "Scene column"
    )

    axis.set_ylabel(
        "Scene row"
    )

    figure.colorbar(
        image,
        ax=axis,
        label="Hierarchical Cluster ID",
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        / f"{basename}_hierarchical_clusters.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    # Hierarchical confidence PNG
    confidence_figure_data = (
        np.ma.masked_invalid(
            hierarchical_confidence_map
        )
    )

    figure, axis = plt.subplots(
        figsize=(9, 7)
    )

    image = axis.imshow(
        confidence_figure_data,
        cmap="viridis",
        vmin=0,
        vmax=1,
    )

    axis.set_title(
        f"{scene_id}\n"
        f"{split_title} Hierarchical Cluster Confidence "
        f"(Patch Size {patch_size})"
    )

    axis.set_xlabel(
        "Scene column"
    )

    axis.set_ylabel(
        "Scene row"
    )

    figure.colorbar(
        image,
        ax=axis,
        label=(
            "Mean winning hierarchical confidence"
        ),
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        / f"{basename}_hierarchical_confidence.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    print(
        f"[OK] Saved complete hierarchical scene: "
        f"{scene_id}"
    )

    valid_labels = hierarchical_cluster_map[
        hierarchical_cluster_map >= 0
    ]

    cluster_counts = np.bincount(
        valid_labels,
        minlength=num_hierarchical_clusters,
    )

    return cluster_counts


def generate_output(
    scene_dataframe,
    model,
    device,
    output_dir,
    patch_size,
    num_hierarchical_clusters,
    batch_size,
    num_workers,
    split_name,
):

    scene_id = str(
        scene_dataframe
        .iloc[0][
            "scene_id"
        ]
    )

    (
        hierarchical_cluster_map,
        hierarchical_confidence_map,
        coverage_count,
    ) = run_inference(
        scene_dataframe=scene_dataframe,
        model=model,
        device=device,
        patch_size=patch_size,
        num_hierarchical_clusters=num_hierarchical_clusters,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    cluster_counts = plot_clusters(
        scene_id=scene_id,
        hierarchical_cluster_map=hierarchical_cluster_map,
        hierarchical_confidence_map=hierarchical_confidence_map,
        coverage_count=coverage_count,
        output_dir=output_dir,
        patch_size=patch_size,
        num_hierarchical_clusters=num_hierarchical_clusters,
        split_name=split_name,
    )

    return cluster_counts


# Prediction
def predict(
    yml_conf,
    checkpoint_path,
    heir_checkpoint_path,
    patch_size,
    output_dir,
    batch_size,
    num_workers,
    max_scenes,
    overwrite,
    device_name,
    split_name,
):

    manifest_path = Path(
        yml_conf[
            "data"
        ][
            "manifest"
        ]
    )

    if not manifest_path.is_absolute():

        manifest_path = (
            PROJECT_ROOT
            / manifest_path
        )

    dataframe = pd.read_csv(
        manifest_path
    )

    split_dataframe = dataframe[
        dataframe[
            "split"
        ].astype(str)
        == split_name
    ].copy()

    if len(split_dataframe) == 0:

        available_splits = sorted(
            dataframe[
                "split"
            ]
            .astype(str)
            .unique()
        )

        raise RuntimeError(
            f"No {split_name} patches were found "
            f"in the manifest. "
            f"Available splits: {available_splits}"
        )

    scene_ids = sorted(
        split_dataframe[
            "scene_id"
        ]
        .astype(str)
        .unique()
    )

    if max_scenes is not None:

        scene_ids = (
            scene_ids[
                :max_scenes
            ]
        )

    print(
        f"[INFO] Manifest: "
        f"{manifest_path}"
    )

    print(
        f"[INFO] Split: "
        f"{split_name}"
    )

    print(
        f"[INFO] {split_name} patches: "
        f"{len(split_dataframe)}"
    )

    print(
        f"[INFO] {split_name} scenes selected: "
        f"{len(scene_ids)}"
    )

    parent_num_clusters = int(
        yml_conf[
            "cluster"
        ][
            "num_classes"
        ]
    )

    child_num_clusters = int(
        yml_conf[
            "cluster"
        ][
            "heir"
        ][
            "num_classes"
        ]
    )

    num_hierarchical_clusters = (
        parent_num_clusters
        * child_num_clusters
    )

    if device_name == "auto":

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    else:

        device = torch.device(
            device_name
        )

    print(
        f"[INFO] Device: "
        f"{device}"
    )

    model = get_model(
        yml_conf=yml_conf,
        checkpoint_path=checkpoint_path,
        heir_checkpoint_path=heir_checkpoint_path,
        device=device,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_cluster_counts = np.zeros(
        num_hierarchical_clusters,
        dtype=np.int64,
    )

    processed_scenes = 0
    skipped_scenes = 0
    summary_rows = []

    for scene_index, scene_id in enumerate(
        scene_ids,
        start=1,
    ):

        print(
            f"\n[{scene_index}/"
            f"{len(scene_ids)}] "
            f"Scene: {scene_id}"
        )

        basename = (
            f"{scene_id}"
            f"_ps{patch_size}"
            f"_{split_name}"
        )

        required_outputs = [
            output_dir
            / f"{basename}_hierarchical_clusters.tif",

            output_dir
            / f"{basename}_hierarchical_confidence.tif",

            output_dir
            / f"{basename}_valid_mask.tif",

            output_dir
            / f"{basename}_coverage_count.tif",

            output_dir
            / f"{basename}_hierarchical_clusters.png",

            output_dir
            / f"{basename}_hierarchical_confidence.png",
        ]

        if (
            all(
                path.exists()
                for path in required_outputs
            )
            and not overwrite
        ):

            print(
                "[SKIP] Complete hierarchical scene "
                "outputs already exist."
            )

            existing_cluster_map = tifffile.imread(
                required_outputs[0]
            )

            valid_labels = (
                existing_cluster_map[
                    existing_cluster_map >= 0
                ]
            )

            total_cluster_counts += (
                np.bincount(
                    valid_labels,
                    minlength=num_hierarchical_clusters,
                )
            )

            skipped_scenes += 1

            summary_rows.append({
                "scene_id": scene_id,
                "status": "skipped_existing",
                "split": split_name,
                "patch_size": patch_size,
                "hierarchical_cluster_tif": str(
                    required_outputs[0]
                ),
                "hierarchical_confidence_tif": str(
                    required_outputs[1]
                ),
                "valid_mask_tif": str(
                    required_outputs[2]
                ),
                "coverage_count_tif": str(
                    required_outputs[3]
                ),
                "hierarchical_cluster_png": str(
                    required_outputs[4]
                ),
                "hierarchical_confidence_png": str(
                    required_outputs[5]
                ),
            })

            continue

        scene_dataframe = split_dataframe[
            split_dataframe[
                "scene_id"
            ].astype(str)
            == scene_id
        ].copy()

        cluster_counts = generate_output(
            scene_dataframe=scene_dataframe,
            model=model,
            device=device,
            output_dir=output_dir,
            patch_size=patch_size,
            num_hierarchical_clusters=num_hierarchical_clusters,
            batch_size=batch_size,
            num_workers=num_workers,
            split_name=split_name,
        )

        total_cluster_counts += (
            cluster_counts
        )

        processed_scenes += 1

        summary_rows.append({
            "scene_id": scene_id,
            "status": "processed",
            "split": split_name,
            "patch_size": patch_size,
            "hierarchical_cluster_tif": str(
                required_outputs[0]
            ),
            "hierarchical_confidence_tif": str(
                required_outputs[1]
            ),
            "valid_mask_tif": str(
                required_outputs[2]
            ),
            "coverage_count_tif": str(
                required_outputs[3]
            ),
            "hierarchical_cluster_png": str(
                required_outputs[4]
            ),
            "hierarchical_confidence_png": str(
                required_outputs[5]
            ),
        })

        if device.type == "cuda":

            torch.cuda.empty_cache()

    # Overall hierarchical cluster usage
    total_pixels = int(
        total_cluster_counts.sum()
    )

    usage_path = (
        output_dir
        / f"{split_name}_hierarchical_cluster_usage.csv"
    )

    with open(
        usage_path,
        "w",
        newline="",
    ) as file:

        writer = csv.writer(
            file
        )

        writer.writerow([
            "hierarchical_cluster_id",
            "pixel_count",
            "pixel_percentage",
        ])

        for cluster_id, count in enumerate(
            total_cluster_counts
        ):

            percentage = (
                count
                / max(
                    total_pixels,
                    1,
                )
                * 100.0
            )

            writer.writerow([
                cluster_id,
                int(count),
                f"{percentage:.6f}",
            ])


    # Scene output manifest
    scene_manifest_path = (
        output_dir
        / f"{split_name}_hierarchical_scene_output_manifest.csv"
    )

    with open(
        scene_manifest_path,
        "w",
        newline="",
    ) as file:

        fieldnames = [
            "scene_id",
            "status",
            "split",
            "patch_size",
            "hierarchical_cluster_tif",
            "hierarchical_confidence_tif",
            "valid_mask_tif",
            "coverage_count_tif",
            "hierarchical_cluster_png",
            "hierarchical_confidence_png",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    print(
        f"\n[OK] Hierarchical {split_name} prediction completed."
    )

    print(
        f"[OK] Scenes processed this run: "
        f"{processed_scenes}"
    )

    print(
        f"[OK] Scenes skipped: "
        f"{skipped_scenes}"
    )

    print(
        f"[OK] Output directory: "
        f"{output_dir}"
    )

    print(
        f"[OK] Hierarchical cluster usage: "
        f"{usage_path}"
    )

    print(
        f"[OK] Scene manifest: "
        f"{scene_manifest_path}"
    )


def predict_outside(
    yml_fpath,
    checkpoint_path,
    heir_checkpoint_path,
    patch_size,
    output_dir,
    batch_size,
    num_workers,
    max_scenes,
    overwrite,
    device_name,
    split_name,
):

    yml_fpath = Path(
        yml_fpath
    )

    if not yml_fpath.is_absolute():

        yml_fpath = (
            PROJECT_ROOT
            / yml_fpath
        )

    with open(
        yml_fpath,
        "r",
        encoding="utf-8",
    ) as file:

        yml_conf = yaml.safe_load(
            file
        )

    if output_dir is None:

        output_dir = (
            PROJECT_ROOT
            / yml_conf[
                "output"
            ][
                "out_dir"
            ]
            / f"{split_name}_heir_full_scenes"
        )

    elif not output_dir.is_absolute():

        output_dir = (
            PROJECT_ROOT
            / output_dir
        )

    predict(
        yml_conf=yml_conf,
        checkpoint_path=checkpoint_path,
        heir_checkpoint_path=heir_checkpoint_path,
        patch_size=patch_size,
        output_dir=output_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        max_scenes=max_scenes,
        overwrite=overwrite,
        device_name=device_name,
        split_name=split_name,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Run hierarchical prediction and reconstruct complete TEMPO scenes "
            "for a selected manifest split."
        )
    )

    parser.add_argument(
        "-y",
        "--yaml",
        type=Path,
        required=True,
        help=(
            "YAML configuration file."
        ),
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help=(
            "Trained level-1 parent Lightning checkpoint."
        ),
    )

    parser.add_argument(
        "--heir-checkpoint",
        type=Path,
        required=True,
        help=(
            "Trained hierarchical child-head checkpoint."
        ),
    )

    parser.add_argument(
        "--patch-size",
        type=int,
        required=True,
        choices=[
            48,
            96,
        ],
    )

    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=[
            "train",
            "val",
            "test",
        ],
        help=(
            "Manifest split to generate full-scene hierarchical outputs."
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help=(
            "Optional number of scenes "
            "for a small prediction test."
        ),
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    predict_outside(
        yml_fpath=args.yaml,
        checkpoint_path=args.checkpoint,
        heir_checkpoint_path=args.heir_checkpoint,
        patch_size=args.patch_size,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_scenes=args.max_scenes,
        overwrite=args.overwrite,
        device_name=args.device,
        split_name=args.split,
    )
