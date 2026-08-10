#!/usr/bin/env python3

from pathlib import Path
import argparse
import torch
import numpy as np


def get_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ["state_dict", "model", "model_state_dict"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--patch-dir",
        type=Path,
        default=Path("data/prithvi_patches_128_test/patches_npy"),
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("weights/prithvi_300m_tl.pt"),
    )
    args = parser.parse_args()

    patch_files = sorted(args.patch_dir.glob("*.npy"))
    if not patch_files:
        raise FileNotFoundError(f"No patch npy files found in {args.patch_dir}")

    patch_path = patch_files[0]
    patch = np.load(patch_path)

    print("[INFO] Patch file:", patch_path)
    print("[INFO] Original patch shape:", patch.shape)

    if patch.ndim != 3:
        raise RuntimeError(f"Expected patch shape C×H×W, got {patch.shape}")

    c, h, w = patch.shape

    x = torch.from_numpy(patch).float()

    # C×H×W -> B×C×T×H×W
    x = x.unsqueeze(0).unsqueeze(2)

    print("[INFO] Tensor shape for Conv3d patch embedding:", tuple(x.shape))

    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = get_state_dict(ckpt)

    weight_key = "encoder.patch_embed.proj.weight"
    bias_key = "encoder.patch_embed.proj.bias"
    pos_key = "encoder.pos_embed"

    if weight_key not in state:
        raise KeyError(f"Cannot find {weight_key} in checkpoint.")

    weight = state[weight_key]
    bias = state.get(bias_key, None)

    print("[INFO] Checkpoint patch_embed weight:", tuple(weight.shape))

    out_channels = weight.shape[0]
    in_channels = weight.shape[1]
    kernel_t = weight.shape[2]
    kernel_h = weight.shape[3]
    kernel_w = weight.shape[4]

    if c != in_channels:
        raise RuntimeError(
            f"Channel mismatch: patch has {c} channels, "
            f"but checkpoint expects {in_channels} channels."
        )

    patch_embed = torch.nn.Conv3d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=(kernel_t, kernel_h, kernel_w),
        stride=(kernel_t, kernel_h, kernel_w),
        bias=bias is not None,
    )

    patch_embed.weight.data.copy_(weight)

    if bias is not None:
        patch_embed.bias.data.copy_(bias)

    patch_embed.eval()

    with torch.no_grad():
        y = patch_embed(x)

    print("[OK] Patch embedding forward succeeded.")
    print("[INFO] Patch embedding output shape:", tuple(y.shape))

    # B×D×T'×H'×W' -> B×tokens×D
    tokens = y.flatten(2).transpose(1, 2)

    print("[INFO] Token tensor shape:", tuple(tokens.shape))

    if pos_key in state:
        pos_embed = state[pos_key]
        print("[INFO] Checkpoint encoder.pos_embed shape:", tuple(pos_embed.shape))

        checkpoint_token_count = pos_embed.shape[1]
        current_token_count_with_cls = tokens.shape[1] + 1

        print("[INFO] Current image tokens:", tokens.shape[1])
        print("[INFO] Current tokens + cls:", current_token_count_with_cls)
        print("[INFO] Checkpoint tokens + cls:", checkpoint_token_count)

        if current_token_count_with_cls == checkpoint_token_count:
            print("[OK] Token count matches checkpoint positional embedding.")
        else:
            print("[WARN] Token count does NOT match checkpoint positional embedding.")
            print("[WARN] Full encoder forward may need positional embedding interpolation or adaptation.")

    print("\n[SUMMARY]")
    print(f"Input patch: {c}×{h}×{w}")
    print(f"Conv3d input: {tuple(x.shape)}")
    print(f"Patch embedding output: {tuple(y.shape)}")
    print(f"Token output: {tuple(tokens.shape)}")


if __name__ == "__main__":
    main()

