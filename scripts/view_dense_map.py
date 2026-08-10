#!/usr/bin/env python3

from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt


def normalize_01(x):
    x = x.astype(np.float32)
    x_min = np.nanmin(x)
    x_max = np.nanmax(x)

    if x_max - x_min < 1e-8:
        return np.zeros_like(x)

    return (x - x_min) / (x_max - x_min)


def pca_rgb(feature_chw):
    """
    feature_chw: C x H x W
    Return: H x W x 3 pseudo-RGB image
    """
    c, h, w = feature_chw.shape

    x = feature_chw.reshape(c, h * w).T  # HW x C
    x = x - x.mean(axis=0, keepdims=True)

    # SVD PCA
    u, s, vt = np.linalg.svd(x, full_matrices=False)

    pcs = x @ vt[:3].T  # HW x 3
    pcs = pcs.reshape(h, w, 3)

    rgb = np.zeros_like(pcs)

    for i in range(3):
        rgb[:, :, i] = normalize_01(pcs[:, :, i])

    return rgb


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/decoder_debug/segformer_like_one_patch_ps48.npz"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/decoder_debug/figures"),
    )

    args = parser.parse_args()

    data = np.load(args.input)

    print("[INFO] Input file:", args.input)
    print("[INFO] Arrays:")
    for k in data.files:
        arr = data[k]
        print(" ", k, arr.shape, arr.dtype)

    dense = data["dense_feature"]  # 64 x 48 x 48

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Visualize channel 0
    ch0 = dense[0]
    ch0_img = normalize_01(ch0)

    ch0_png = args.output_dir / "dense_feature_channel0.png"

    plt.figure(figsize=(5, 4))
    plt.imshow(ch0_img)
    plt.colorbar(label="Normalized channel value")
    plt.title("Dense Feature Channel 0")
    plt.xlabel("Pixel column")
    plt.ylabel("Pixel row")
    plt.tight_layout()
    plt.savefig(ch0_png, dpi=200)
    plt.close()

    print("[OK] Saved:", ch0_png)

    # 2. Visualize feature norm
    norm_map = np.linalg.norm(dense, axis=0)
    norm_img = normalize_01(norm_map)

    norm_png = args.output_dir / "dense_feature_norm_map.png"

    plt.figure(figsize=(5, 4))
    plt.imshow(norm_img)
    plt.colorbar(label="Normalized feature norm")
    plt.title("Dense Feature Norm Map")
    plt.xlabel("Pixel column")
    plt.ylabel("Pixel row")
    plt.tight_layout()
    plt.savefig(norm_png, dpi=200)
    plt.close()

    print("[OK] Saved:", norm_png)

    # 3. PCA pseudo-RGB visualization
    rgb = pca_rgb(dense)

    rgb_png = args.output_dir / "dense_feature_pca_rgb.png"

    plt.figure(figsize=(5, 5))
    plt.imshow(rgb)
    plt.title("Dense Feature PCA Pseudo-RGB")
    plt.xlabel("Pixel column")
    plt.ylabel("Pixel row")
    plt.tight_layout()
    plt.savefig(rgb_png, dpi=200)
    plt.close()

    print("[OK] Saved:", rgb_png)


if __name__ == "__main__":
    main()
