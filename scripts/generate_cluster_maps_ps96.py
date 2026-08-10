#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


from models.deep_cluster.pri_segf_iic_ps96 import (
    PrithviSegfIIC,
)

from datasets.tempo_patch_module_ps96 import (
    TempoPatchDataset,
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-y",
        "--yaml",
        default="configs/pri_segf_iic_ps96.yaml",
    )

    parser.add_argument(
        "--checkpoint",
        default=None,
    )

    parser.add_argument(
        "--split",
        default="val",
        choices=["train", "val", "test"],
    )

    parser.add_argument(
        "--max-patches",
        type=int,
        default=20,
    )

    args = parser.parse_args()

    # Configuration
    with open(
        args.yaml,
        "r",
        encoding="utf-8",
    ) as file:

        yml_conf = yaml.safe_load(file)

    num_classes = yml_conf[
        "cluster"
    ]["num_classes"]

    feature_maps = yml_conf[
        "cluster"
    ]["feature_maps"]

    gauss_stdev = yml_conf[
        "cluster"
    ]["gauss_noise_stdev"]

    lambda_iid = yml_conf[
        "cluster"
    ]["lambda"]

    encoder_checkpoint = yml_conf[
        "model"
    ]["encoder_checkpoint"]

    embed_dim = yml_conf[
        "model"
    ]["embed_dim"]

    dense_channels = yml_conf[
        "model"
    ]["dense_channels"]

    lr = yml_conf[
        "cluster"
    ]["training"]["learning_rate"]

    weight_decay = yml_conf[
        "cluster"
    ]["training"]["weight_decay"]

    output_root = PROJECT_ROOT / yml_conf[
        "output"
    ]["out_dir"]

    if args.checkpoint is None:

        checkpoint_path = (
            output_root
            / "full_model"
            / "last.ckpt"
        )

    else:

        checkpoint_path = Path(
            args.checkpoint
        )

        if not checkpoint_path.is_absolute():
            checkpoint_path = (
                PROJECT_ROOT
                / checkpoint_path
            )

    output_dir = (
        output_root
        / f"cluster_maps_{args.split}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"[INFO] Device: {device}"
    )

    print(
        f"[INFO] Checkpoint: {checkpoint_path}"
    )

    print(
        f"[INFO] Number of clusters: {num_classes}"
    )

    # Dataset
    dataset = TempoPatchDataset(
        yml_conf["data"]["manifest"],
        split=args.split,
    )

    data_loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=4,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    # Model
    model = PrithviSegfIIC(
        encoder_checkpoint=encoder_checkpoint,
        num_classes=num_classes,
        feature_maps=feature_maps,
        gauss_stdev=gauss_stdev,
        lambda_iid=lambda_iid,
        embed_dim=embed_dim,
        dense_channels=dense_channels,
        lr=lr,
        weight_decay=weight_decay,
        finetune_encoder=False,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    # Count how many pixels use each cluster
    cluster_counts = np.zeros(
        num_classes,
        dtype=np.int64,
    )

    processed = 0

    # Discrete colormap for K clusters
    cmap = plt.get_cmap(
        "turbo",
        num_classes,
    )

    # Inference
    with torch.inference_mode():

        for batch in data_loader:

            images = batch["image"].to(
                device,
                non_blocking=True,
            )

            logits = model(
                images
            )

            probabilities = torch.softmax(
                logits.float(),
                dim=1,
            )

            cluster_maps = probabilities.argmax(
                dim=1
            )

            confidence_maps = probabilities.max(
                dim=1
            ).values

            cluster_maps = (
                cluster_maps
                .cpu()
                .numpy()
            )

            confidence_maps = (
                confidence_maps
                .cpu()
                .numpy()
            )

            valid_masks = (
                batch["valid_mask"]
                .cpu()
                .numpy()
                .astype(bool)
            )

            for index, patch_id in enumerate(
                batch["patch_id"]
            ):

                cluster_map = cluster_maps[
                    index
                ].astype(np.int16)

                confidence_map = confidence_maps[
                    index
                ].astype(np.float32)

                valid_mask = valid_masks[
                    index
                ]

                cluster_map[
                    ~valid_mask
                ] = -1

                confidence_map[
                    ~valid_mask
                ] = np.nan

                # Save numerical outputs
                np.savez_compressed(
                    output_dir
                    / f"{patch_id}_clusters.npz",
                    cluster_map=cluster_map,
                    confidence_map=confidence_map,
                    valid_mask=valid_mask,
                )

                valid_clusters = cluster_map[
                    valid_mask
                ]

                cluster_counts += np.bincount(
                    valid_clusters,
                    minlength=num_classes,
                )

                # Cluster figure
                figure_map = np.ma.masked_where(
                    cluster_map < 0,
                    cluster_map,
                )

                plt.figure(
                    figsize=(5, 5)
                )

                plt.imshow(
                    figure_map,
                    cmap=cmap,
                    vmin=0,
                    vmax=num_classes - 1,
                    interpolation="nearest",
                )

                plt.title(
                    f"{patch_id} — Context-Free Clusters"
                )

                plt.axis("off")

                plt.colorbar(
                    ticks=np.arange(
                        0,
                        num_classes,
                        5,
                    ),
                    fraction=0.046,
                    pad=0.04,
                )

                plt.tight_layout()

                plt.savefig(
                    output_dir
                    / f"{patch_id}_clusters.png",
                    dpi=200,
                    bbox_inches="tight",
                )

                plt.close()

                # Confidence figure
                plt.figure(
                    figsize=(5, 5)
                )

                plt.imshow(
                    confidence_map,
                    vmin=0,
                    vmax=1,
                )

                plt.title(
                    f"{patch_id} — Cluster Confidence"
                )

                plt.axis("off")
                plt.colorbar()
                plt.tight_layout()

                plt.savefig(
                    output_dir
                    / f"{patch_id}_confidence.png",
                    dpi=200,
                    bbox_inches="tight",
                )

                plt.close()

                processed += 1

                print(
                    f"[INFO] Saved {patch_id}",
                    flush=True,
                )

                if processed >= args.max_patches:
                    break

            if processed >= args.max_patches:
                break

    # Cluster usage
    total_pixels = cluster_counts.sum()

    cluster_percentages = (
        cluster_counts
        / max(total_pixels, 1)
        * 100
    )

    usage_path = (
        output_dir
        / "cluster_usage.csv"
    )

    usage = np.column_stack(
        (
            np.arange(num_classes),
            cluster_counts,
            cluster_percentages,
        )
    )

    np.savetxt(
        usage_path,
        usage,
        delimiter=",",
        header=(
            "cluster_id,pixel_count,"
            "pixel_percentage"
        ),
        comments="",
        fmt=["%d", "%d", "%.6f"],
    )

    print(
        f"\n[OK] Processed patches: {processed}"
    )

    print(
        f"[OK] Results: {output_dir}"
    )

    print(
        f"[OK] Cluster usage: {usage_path}"
    )


if __name__ == "__main__":
    main()
