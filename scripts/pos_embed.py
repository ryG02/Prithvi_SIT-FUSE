#!/usr/bin/env python3

from pathlib import Path
import argparse
import torch
import torch.nn.functional as F


def get_state_dict_ref(ckpt):
    """
    Return a reference to the state_dict inside the checkpoint.
    This modifies the original checkpoint object in-place.
    """
    if isinstance(ckpt, dict):
        for key in ["state_dict", "model", "model_state_dict"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def adapt_pos_embed_single_frame(
    pos_embed: torch.Tensor,
    old_t: int,
    old_h: int,
    old_w: int,
    new_t: int,
    new_h: int,
    new_w: int,
):
    """
    Adapt positional embedding from:
      1 × (1 + old_t * old_h * old_w) × D
    to:
      1 × (1 + new_t * new_h * new_w) × D

    For single-frame input, we average over the old temporal dimension first,
    then interpolate the spatial grid.
    """

    if pos_embed.ndim != 3:
        raise ValueError(f"Expected pos_embed to be 3D, got {pos_embed.shape}")

    b, n, d = pos_embed.shape

    if b != 1:
        raise ValueError(f"Expected batch dimension 1 for pos_embed, got {b}")

    expected_old_tokens = 1 + old_t * old_h * old_w

    if n != expected_old_tokens:
        raise ValueError(
            f"pos_embed length mismatch. Got {n}, expected {expected_old_tokens} "
            f"from old_t={old_t}, old_h={old_h}, old_w={old_w}."
        )

    cls_pos = pos_embed[:, :1, :]
    grid_pos = pos_embed[:, 1:, :]

    # 1 × (T*H*W) × D -> 1 × T × H × W × D
    grid_pos = grid_pos.reshape(1, old_t, old_h, old_w, d)

    # 1 × T × H × W × D -> 1 × D × T × H × W
    grid_pos = grid_pos.permute(0, 4, 1, 2, 3).contiguous()

    if new_t == 1:
        # Average pretrained temporal positions into one time-agnostic frame.
        # 1 × D × T × H × W -> 1 × D × 1 × H × W
        grid_pos = grid_pos.mean(dim=2, keepdim=True)

        # Interpolate spatial grid only, keeping T=1.
        grid_pos = F.interpolate(
            grid_pos,
            size=(1, new_h, new_w),
            mode="trilinear",
            align_corners=False,
        )
    else:
        # General case: interpolate temporal and spatial dimensions together.
        grid_pos = F.interpolate(
            grid_pos,
            size=(new_t, new_h, new_w),
            mode="trilinear",
            align_corners=False,
        )

    # 1 × D × T × H × W -> 1 × T × H × W × D
    grid_pos = grid_pos.permute(0, 2, 3, 4, 1).contiguous()

    # 1 × T × H × W × D -> 1 × (T*H*W) × D
    grid_pos = grid_pos.reshape(1, new_t * new_h * new_w, d)

    new_pos_embed = torch.cat([cls_pos, grid_pos], dim=1)

    return new_pos_embed


def main():
    parser = argparse.ArgumentParser(
        description="Adapt Prithvi positional embedding for a new input size."
    )

    parser.add_argument(
        "--input-ckpt",
        type=Path,
        default=Path("weights/prithvi_300m_tl.pt"),
    )

    parser.add_argument(
        "--output-ckpt",
        type=Path,
        default=Path("weights/prithvi_300m_tl_single_T1_ps48_pos10.pt"),
    )

    parser.add_argument("--old-t", type=int, default=4)
    parser.add_argument("--old-h", type=int, default=14)
    parser.add_argument("--old-w", type=int, default=14)

    parser.add_argument("--new-t", type=int, default=1)
    parser.add_argument("--new-h", type=int, default=3)
    parser.add_argument("--new-w", type=int, default=3)

    args = parser.parse_args()

    print(f"[INFO] Loading checkpoint: {args.input_ckpt}")

    ckpt = torch.load(args.input_ckpt, map_location="cpu")
    state = get_state_dict_ref(ckpt)

    keys_to_adapt = [
        "encoder.pos_embed",
        "decoder.decoder_pos_embed",
    ]

    for key in keys_to_adapt:
        if key not in state:
            print(f"[SKIP] {key} not found.")
            continue

        old_pos = state[key]
        print(f"[INFO] {key} old shape: {tuple(old_pos.shape)}")

        new_pos = adapt_pos_embed_single_frame(
            pos_embed=old_pos,
            old_t=args.old_t,
            old_h=args.old_h,
            old_w=args.old_w,
            new_t=args.new_t,
            new_h=args.new_h,
            new_w=args.new_w,
        )

        state[key] = new_pos

        print(f"[OK] {key} new shape: {tuple(new_pos.shape)}")

    args.output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.output_ckpt)

    print(f"\n[OK] Saved adapted checkpoint to: {args.output_ckpt}")
    print(
        f"[SUMMARY] Target token length = "
        f"1 CLS + {args.new_t}×{args.new_h}×{args.new_w} = "
        f"{1 + args.new_t * args.new_h * args.new_w}"
    )


if __name__ == "__main__":
    main()
