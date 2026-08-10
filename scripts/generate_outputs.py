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


# Dataset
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
    patch_size,
    checkpoint_path,
    device,
):

    if patch_size == 48:

        from models.deep_cluster.pri_segf_iic_ps48 import (
            PrithviSegfIIC,
        )

    elif patch_size == 96:

        from models.deep_cluster.pri_segf_iic_ps96 import (
            PrithviSegfIIC,
        )

    else:

        raise ValueError(
            "Only patch sizes 48 and 96 "
            "are supported."
        )

    model = PrithviSegfIIC(
        encoder_checkpoint=(
            yml_conf[
                "model"
            ][
                "encoder_checkpoint"
            ]
        ),

        num_classes=(
            yml_conf[
                "cluster"
            ][
                "num_classes"
            ]
        ),

        feature_maps=(
            yml_conf[
                "cluster"
            ][
                "feature_maps"
            ]
        ),

        gauss_stdev=(
            yml_conf[
                "cluster"
            ][
                "gauss_noise_stdev"
            ]
        ),

        lambda_iid=(
            yml_conf[
                "cluster"
            ][
                "lambda"
            ]
        ),

        embed_dim=(
            yml_conf[
                "model"
            ][
                "embed_dim"
            ]
        ),

        dense_channels=(
            yml_conf[
                "model"
            ][
                "dense_channels"
            ]
        ),

        lr=(
            yml_conf[
                "cluster"
            ][
                "training"
            ][
                "learning_rate"
            ]
        ),

        weight_decay=(
            yml_conf[
                "cluster"
            ][
                "training"
            ][
                "weight_decay"
            ]
        ),

        finetune_encoder=False,
    )

    checkpoint_path = Path(
        checkpoint_path
    )

    if not checkpoint_path.is_absolute():

        checkpoint_path = (
            PROJECT_ROOT
            / checkpoint_path
        )

    print(
        f"[INFO] Loading checkpoint: "
        f"{checkpoint_path}"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    state_dict = checkpoint.get(
        "state_dict",
        checkpoint,
    )

    load_result = model.load_state_dict(
        state_dict,
        strict=False,
    )

    print(
        f"[INFO] Checkpoint epoch: "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

    print(
        f"[INFO] Checkpoint global step: "
        f"{checkpoint.get('global_step', 'unknown')}"
    )

    print(
        f"[INFO] Missing keys: "
        f"{len(load_result.missing_keys)}"
    )

    print(
        f"[INFO] Unexpected keys: "
        f"{len(load_result.unexpected_keys)}"
    )

    if load_result.missing_keys:

        print(
            "[INFO] First missing keys:"
        )

        for key in load_result.missing_keys[:10]:

            print(
                f"  {key}"
            )

    if load_result.unexpected_keys:

        print(
            "[INFO] First unexpected keys:"
        )

        for key in load_result.unexpected_keys[:10]:

            print(
                f"  {key}"
            )

    model.to(
        device
    )

    model.eval()

    return model


# Inference
def run_inference(
    scene_dataframe,
    model,
    device,
    patch_size,
    num_clusters,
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

    probability_sum = np.zeros(
        (
            num_clusters,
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

            start_time = time.time()

            logits = model(
                images
            )

            probabilities = torch.softmax(
                logits.float(),
                dim=1,
            )

            end_time = time.time()

            inference_times.append(
                end_time - start_time
            )

            probabilities = (
                probabilities
                .detach()
                .cpu()
                .numpy()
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

                patch_probabilities = (
                    probabilities[
                        sample_index,
                        :,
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

                probability_sum[
                    :,
                    row_start:row_end,
                    col_start:col_end,
                ] += (
                    patch_probabilities
                    * patch_valid_mask[
                        None,
                        :,
                        :,
                    ]
                )

                coverage_count[
                    row_start:row_end,
                    col_start:col_end,
                ] += (
                    patch_valid_mask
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

    mean_probabilities = np.zeros_like(
        probability_sum,
        dtype=np.float32,
    )

    mean_probabilities[
        :,
        covered,
    ] = (
        probability_sum[
            :,
            covered,
        ]
        / coverage_count[
            covered
        ][
            None,
            :
        ]
    )

    cluster_map = np.full(
        (
            scene_height,
            scene_width,
        ),
        -1,
        dtype=np.int16,
    )

    confidence_map = np.full(
        (
            scene_height,
            scene_width,
        ),
        np.nan,
        dtype=np.float32,
    )

    cluster_map[
        covered
    ] = np.argmax(
        mean_probabilities[
            :,
            covered,
        ],
        axis=0,
    ).astype(
        np.int16
    )

    confidence_map[
        covered
    ] = np.max(
        mean_probabilities[
            :,
            covered,
        ],
        axis=0,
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
        cluster_map,
        confidence_map,
        coverage_count,
        mean_probabilities,
    )


# TIFF output
def save_scene_tiffs(
    scene_id,
    cluster_map,
    confidence_map,
    coverage_count,
    mean_probabilities,
    output_dir,
    patch_size,
):

    basename = (
        f"{scene_id}"
        f"_ps{patch_size}"
        "_test"
    )

    valid_mask = (
        coverage_count > 0
    )

    cluster_tif = (
        cluster_map
        .astype(np.int16)
    )

    confidence_tif = np.where(
        valid_mask,
        confidence_map,
        -1.0,
    ).astype(
        np.float32
    )

    probability_tif = (
        mean_probabilities
        .astype(np.float32)
        .copy()
    )

    probability_tif[
        :,
        ~valid_mask,
    ] = 0.0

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

    cluster_path = (
        output_dir
        / f"{basename}_clusters.tif"
    )

    confidence_path = (
        output_dir
        / f"{basename}_confidence.tif"
    )

    probability_path = (
        output_dir
        / f"{basename}_probabilities.tif"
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
        cluster_path,
        cluster_tif,
        metadata={
            "axes": "YX",
            "nodata": -1,
        },
    )

    tifffile.imwrite(
        confidence_path,
        confidence_tif,
        metadata={
            "axes": "YX",
            "nodata": -1.0,
        },
    )

    tifffile.imwrite(
        probability_path,
        probability_tif,
        metadata={
            "axes": "CYX",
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
        f"  {cluster_path}"
    )

    print(
        f"  {confidence_path}"
    )

    print(
        f"  {probability_path}"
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
    cluster_map,
    confidence_map,
    coverage_count,
    mean_probabilities,
    output_dir,
    patch_size,
    num_clusters,
):

    basename = (
        f"{scene_id}"
        f"_ps{patch_size}"
        "_test"
    )

    output_npz = (
        output_dir
        / (
            f"{basename}"
            "_scene_results.npz"
        )
    )

    np.savez_compressed(
        output_npz,
        cluster_map=cluster_map,
        confidence_map=confidence_map,
        coverage_count=coverage_count,
        mean_probabilities=mean_probabilities,
        scene_id=np.array(
            scene_id
        ),
        patch_size=np.array(
            patch_size
        ),
        num_clusters=np.array(
            num_clusters
        ),
    )

    save_scene_tiffs(
        scene_id=scene_id,
        cluster_map=cluster_map,
        confidence_map=confidence_map,
        coverage_count=coverage_count,
        mean_probabilities=mean_probabilities,
        output_dir=output_dir,
        patch_size=patch_size,
    )

    # Cluster PNG
    cluster_figure_data = (
        np.ma.masked_where(
            cluster_map < 0,
            cluster_map,
        )
    )

    figure, axis = plt.subplots(
        figsize=(9, 7)
    )

    image = axis.imshow(
        cluster_figure_data,
        cmap=plt.get_cmap(
            "turbo",
            num_clusters,
        ),
        vmin=0,
        vmax=num_clusters - 1,
        interpolation="nearest",
    )

    axis.set_title(
        f"{scene_id}\n"
        f"Test Context-Free Clusters "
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
        label="Cluster ID",
        ticks=np.arange(
            0,
            num_clusters,
            5,
        ),
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        / f"{basename}_clusters.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    # Confidence PNG
    confidence_figure_data = (
        np.ma.masked_invalid(
            confidence_map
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
        f"Test Cluster Confidence "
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
            "Maximum cluster probability"
        ),
    )

    figure.tight_layout()

    figure.savefig(
        output_dir
        / f"{basename}_confidence.png",
        dpi=250,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    print(
        f"[OK] Saved complete scene: "
        f"{scene_id}"
    )

    valid_labels = cluster_map[
        cluster_map >= 0
    ]

    cluster_counts = np.bincount(
        valid_labels,
        minlength=num_clusters,
    )

    return cluster_counts


def generate_output(
    scene_dataframe,
    model,
    device,
    output_dir,
    patch_size,
    num_clusters,
    batch_size,
    num_workers,
):

    scene_id = str(
        scene_dataframe
        .iloc[0][
            "scene_id"
        ]
    )

    (
        cluster_map,
        confidence_map,
        coverage_count,
        mean_probabilities,
    ) = run_inference(
        scene_dataframe=scene_dataframe,
        model=model,
        device=device,
        patch_size=patch_size,
        num_clusters=num_clusters,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    cluster_counts = plot_clusters(
        scene_id=scene_id,
        cluster_map=cluster_map,
        confidence_map=confidence_map,
        coverage_count=coverage_count,
        mean_probabilities=mean_probabilities,
        output_dir=output_dir,
        patch_size=patch_size,
        num_clusters=num_clusters,
    )

    return cluster_counts


# Prediction
def predict(
    yml_conf,
    checkpoint_path,
    patch_size,
    output_dir,
    batch_size,
    num_workers,
    max_scenes,
    overwrite,
    device_name,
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

    test_dataframe = dataframe[
        dataframe[
            "split"
        ].astype(str)
        == "test"
    ].copy()

    if len(test_dataframe) == 0:

        raise RuntimeError(
            "No test patches were found "
            "in the manifest."
        )

    scene_ids = sorted(
        test_dataframe[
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
        f"[INFO] Test patches: "
        f"{len(test_dataframe)}"
    )

    print(
        f"[INFO] Test scenes selected: "
        f"{len(scene_ids)}"
    )

    num_clusters = int(
        yml_conf[
            "cluster"
        ][
            "num_classes"
        ]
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
        patch_size=patch_size,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_cluster_counts = np.zeros(
        num_clusters,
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
            "_test"
        )

        required_outputs = [
            output_dir
            / (
                f"{basename}"
                "_scene_results.npz"
            ),

            output_dir
            / f"{basename}_clusters.png",

            output_dir
            / f"{basename}_confidence.png",

            output_dir
            / f"{basename}_clusters.tif",

            output_dir
            / f"{basename}_confidence.tif",

            output_dir
            / f"{basename}_probabilities.tif",

            output_dir
            / f"{basename}_valid_mask.tif",

            output_dir
            / f"{basename}_coverage_count.tif",
        ]

        if (
            all(
                path.exists()
                for path in required_outputs
            )
            and not overwrite
        ):

            print(
                "[SKIP] Complete scene "
                "outputs already exist."
            )

            existing_npz = np.load(
                required_outputs[0]
            )

            existing_cluster_map = (
                existing_npz[
                    "cluster_map"
                ]
            )

            valid_labels = (
                existing_cluster_map[
                    existing_cluster_map >= 0
                ]
            )

            total_cluster_counts += (
                np.bincount(
                    valid_labels,
                    minlength=num_clusters,
                )
            )

            skipped_scenes += 1

            summary_rows.append({
                "scene_id": scene_id,
                "status": "skipped_existing",
                "patch_size": patch_size,
                "output_npz": str(
                    required_outputs[0]
                ),
                "cluster_tif": str(
                    required_outputs[3]
                ),
                "confidence_tif": str(
                    required_outputs[4]
                ),
                "probabilities_tif": str(
                    required_outputs[5]
                ),
            })

            continue

        scene_dataframe = test_dataframe[
            test_dataframe[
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
            num_clusters=num_clusters,
            batch_size=batch_size,
            num_workers=num_workers,
        )

        total_cluster_counts += (
            cluster_counts
        )

        processed_scenes += 1

        summary_rows.append({
            "scene_id": scene_id,
            "status": "processed",
            "patch_size": patch_size,
            "output_npz": str(
                required_outputs[0]
            ),
            "cluster_tif": str(
                required_outputs[3]
            ),
            "confidence_tif": str(
                required_outputs[4]
            ),
            "probabilities_tif": str(
                required_outputs[5]
            ),
        })

        if device.type == "cuda":

            torch.cuda.empty_cache()

    # Overall cluster usage
    total_pixels = int(
        total_cluster_counts.sum()
    )

    usage_path = (
        output_dir
        / "test_cluster_usage.csv"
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
            "cluster_id",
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
        / "test_scene_output_manifest.csv"
    )

    with open(
        scene_manifest_path,
        "w",
        newline="",
    ) as file:

        fieldnames = [
            "scene_id",
            "status",
            "patch_size",
            "output_npz",
            "cluster_tif",
            "confidence_tif",
            "probabilities_tif",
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
        "\n[OK] Test prediction completed."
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
        f"[OK] Cluster usage: "
        f"{usage_path}"
    )

    print(
        f"[OK] Scene manifest: "
        f"{scene_manifest_path}"
    )


def predict_outside(
    yml_fpath,
    checkpoint_path,
    patch_size,
    output_dir,
    batch_size,
    num_workers,
    max_scenes,
    overwrite,
    device_name,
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
            / "test_full_scenes"
        )

    elif not output_dir.is_absolute():

        output_dir = (
            PROJECT_ROOT
            / output_dir
        )

    predict(
        yml_conf=yml_conf,
        checkpoint_path=checkpoint_path,
        patch_size=patch_size,
        output_dir=output_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        max_scenes=max_scenes,
        overwrite=overwrite,
        device_name=device_name,
    )    



if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Run held-out test prediction "
            "and reconstruct complete TEMPO scenes."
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
            "Trained Lightning checkpoint."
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
            "Optional number of test scenes "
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
        patch_size=args.patch_size,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_scenes=args.max_scenes,
        overwrite=args.overwrite,
        device_name=args.device,
    )
