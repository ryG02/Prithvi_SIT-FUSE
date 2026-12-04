#!/usr/bin/env python3

from pathlib import Path
import argparse
import csv
import inspect
import sys

import numpy as np
import pandas as pd
import torch


def import_prithvi_vit():
    from terratorch.models.backbones.prithvi_mae import PrithviViT
    return PrithviViT


def get_state_dict(ckpt):
    """
    Extract the model state_dict from different possible checkpoint formats.
    """
    if isinstance(ckpt, dict):
        for key in ["state_dict", "model", "model_state_dict"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def build_prithvi_encoder(img_size=48, num_frames=1, in_chans=6):
    """
    Build PrithviViT for single-frame 48x48 TEMPO-6 input.

    Expected input tensor:
        B x 6 x 1 x 48 x 48
    """
    PrithviViT = import_prithvi_vit()
    sig = inspect.signature(PrithviViT)
    params = sig.parameters

    candidate_kwargs = {
        "img_size": img_size,
        "patch_size": 16,
        "num_frames": num_frames,
        "in_chans": in_chans,
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "mlp_ratio": 4.0,
        "encoder_only": True,
    }

    kwargs = {}
    for k, v in candidate_kwargs.items():
        if k in params:
            kwargs[k] = v

    print("[INFO] PrithviViT constructor:")
    print(sig)
    print("[INFO] Using constructor kwargs:")
    print(kwargs)

    model = PrithviViT(**kwargs)
    return model


def choose_state_mapping(model, state):
    """
    Modify the name mapping for checkpoint parameters.
    """
    model_sd = model.state_dict()

    raw = dict(state)

    strip_encoder = {}
    for k, v in state.items():
        if k.startswith("encoder."):
            strip_encoder[k[len("encoder."):]] = v

    candidates = {
        "raw": raw,
        "strip_encoder_prefix": strip_encoder,
    }

    best_name = None
    best_state = None
    best_count = -1

    for name, cand in candidates.items():
        count = 0
        for k, v in cand.items():
            if k in model_sd and hasattr(v, "shape"):
                if tuple(model_sd[k].shape) == tuple(v.shape):
                    count += 1

        print(f"[INFO] Mapping candidate '{name}' matched {count} tensors.")

        if count > best_count:
            best_count = count
            best_name = name
            best_state = cand

    print(f"[INFO] Selected checkpoint key mapping: {best_name}")
    return best_state


def load_checkpoint_into_encoder(model, ckpt_path):
    print(f"[INFO] Loading checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = get_state_dict(ckpt)

    mapped_state = choose_state_mapping(model, state)
    model_sd = model.state_dict()

    loadable = {}
    skipped = []

    for k, v in mapped_state.items():
        if k in model_sd and hasattr(v, "shape"):
            if tuple(model_sd[k].shape) == tuple(v.shape):
                loadable[k] = v
            else:
                skipped.append((k, tuple(v.shape), tuple(model_sd[k].shape)))

    msg = model.load_state_dict(loadable, strict=False)

    print(f"[OK] Loaded {len(loadable)} tensors into Prithvi encoder.")
    print(f"[INFO] Missing keys count: {len(msg.missing_keys)}")
    print(f"[INFO] Unexpected keys count: {len(msg.unexpected_keys)}")

    important = [
        "pos_embed",
        "patch_embed.proj.weight",
        "patch_embed.proj.bias",
    ]

    print("\n[INFO] Important loaded keys:")
    for k in important:
        if k in loadable:
            print(f"  {k}: {tuple(loadable[k].shape)}")
        else:
            print(f"  {k}: NOT LOADED")

    if skipped:
        print("\n[WARN] Some tensors were skipped because of shape mismatch:")
        for item in skipped[:20]:
            print("  ", item)

    if "pos_embed" not in loadable:
        raise RuntimeError(
            "pos_embed was not loaded. Check whether the model uses img_size=48 "
            "and the checkpoint has encoder.pos_embed shape 1x10x1024."
        )

    return model


def load_patch_as_tensor(patch_path):
    """
    Load one patch from .npy.

    Original patch shape:
        6 x 48 x 48

    Converted tensor shape:
        6 x 1 x 48 x 48
    """
    patch = np.load(patch_path)

    if patch.shape != (6, 48, 48):
        raise RuntimeError(f"Expected patch shape (6,48,48), got {patch.shape}: {patch_path}")

    x = torch.from_numpy(patch).float()

    # C x H x W -> C x T x H x W
    x = x.unsqueeze(1)

    return x


def safe_npz_save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, **arrays)

    tmp_path.replace(path)


def extract_tokens_from_output(out):
    """
    Prithvi output from forward test was:
        output: tuple length=3
        output[0]: B x 10 x 1024

    Use output[0] as the token sequence.
    """
    if isinstance(out, torch.Tensor):
        tokens = out
        aux_outputs = {}
    elif isinstance(out, (tuple, list)):
        tokens = out[0]
        aux_outputs = {}
        for i, item in enumerate(out[1:], start=1):
            if isinstance(item, torch.Tensor):
                aux_outputs[f"aux_{i}"] = item
    elif isinstance(out, dict):
        if "tokens" in out:
            tokens = out["tokens"]
        elif "out" in out:
            tokens = out["out"]
        else:
            raise RuntimeError(f"Cannot find token tensor in dict output keys: {list(out.keys())}")
        aux_outputs = {
            k: v for k, v in out.items()
            if isinstance(v, torch.Tensor) and k not in ["tokens", "out"]
        }
    else:
        raise RuntimeError(f"Unsupported Prithvi output type: {type(out)}")

    if tokens.ndim != 3:
        raise RuntimeError(f"Expected token tensor with 3 dims BxNxD, got {tuple(tokens.shape)}")

    return tokens, aux_outputs


def run_forward(model, x):
    """
    Use mask_ratio=0.0 to keep all image tokens.
    """
    try:
        out = model(x, mask_ratio=0.0)
    except TypeError:
        print("[WARN] model(x, mask_ratio=0.0) failed. Falling back to model(x).")
        out = model(x)

    return out


def main():
    parser = argparse.ArgumentParser(
        description="Batch extract Prithvi encoder features for 48x48 TEMPO patches."
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/prithvi_patches_48_test/patch_manifest.csv"),
    )

    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("weights/prithvi_300m_tl_T1_ps48.pt"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/prithvi_encoder_features_ps48"),
    )

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-patches", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[INFO] Device: {device}")

    df = pd.read_csv(args.manifest)

    if args.max_patches is not None:
        df = df.iloc[: args.max_patches].copy()

    print(f"[INFO] Number of patches selected: {len(df)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_dir = args.output_dir / "features_npz"
    feature_dir.mkdir(parents=True, exist_ok=True)

    model = build_prithvi_encoder(
        img_size=48,
        num_frames=1,
        in_chans=6,
    )

    model = load_checkpoint_into_encoder(model, args.ckpt)
    model.to(device)
    model.eval()

    processed = 0
    skipped_existing = 0
    output_rows = []

    batch_tensors = []
    batch_rows = []

    def process_batch(batch_tensors, batch_rows):
        nonlocal processed

        if len(batch_tensors) == 0:
            return

        x = torch.stack(batch_tensors, dim=0).to(device)

        print(f"[INFO] Running batch forward: {tuple(x.shape)}", flush=True)

        with torch.no_grad():
            out = run_forward(model, x)

        tokens, aux_outputs = extract_tokens_from_output(out)

        if tokens.shape[1] != 10:
            raise RuntimeError(
                f"Expected 10 tokens for 48x48 single-frame input, got {tokens.shape[1]}. "
                "Make sure mask_ratio=0.0 is used."
            )

        if tokens.shape[2] != 1024:
            raise RuntimeError(f"Expected token dimension 1024, got {tokens.shape[2]}.")

        tokens_cpu = tokens.detach().cpu()

        # Full token sequence:
        # B x 10 x 1024
        cls_tokens = tokens_cpu[:, 0, :]

        # Image tokens only:
        # B x 9 x 1024
        image_tokens = tokens_cpu[:, 1:, :]

        # Token grid for decoder:
        # B x 1024 x 3 x 3
        token_grids = image_tokens.reshape(image_tokens.shape[0], 3, 3, 1024)
        token_grids = token_grids.permute(0, 3, 1, 2).contiguous()

        # A simple 3x3 map for inspection:
        # B x 3 x 3
        token_norm_maps = token_grids.norm(dim=1)

        aux_cpu = {}
        for k, v in aux_outputs.items():
            aux_cpu[k] = v.detach().cpu()

        for i, row in enumerate(batch_rows):
            patch_id = str(row.get("patch_id", Path(row["patch_npy"]).stem))
            scene_id = str(row.get("scene_id", "unknown"))
            split = str(row.get("split", "unknown"))
            patch_path = str(row["patch_npy"])

            out_path = feature_dir / f"{patch_id}_encoder_features.npz"

            arrays = {
                "tokens": tokens_cpu[i].numpy(),                  # 10 x 1024
                "cls_token": cls_tokens[i].numpy(),              # 1024
                "image_tokens": image_tokens[i].numpy(),         # 9 x 1024
                "token_grid": token_grids[i].numpy(),            # 1024 x 3 x 3
                "token_norm_map": token_norm_maps[i].numpy(),    # 3 x 3
                "patch_id": np.array(patch_id),
                "scene_id": np.array(scene_id),
            }

            for k, v in aux_cpu.items():
                arrays[k] = v[i].numpy()

            safe_npz_save(out_path, **arrays)

            output_rows.append({
                "patch_id": patch_id,
                "scene_id": scene_id,
                "split": split,
                "source_patch_npy": patch_path,
                "encoder_feature_npz": str(out_path),
                "tokens_shape": "10x1024",
                "image_tokens_shape": "9x1024",
                "token_grid_shape": "1024x3x3",
            })

            processed += 1

        print(f"[INFO] Finished batch. Total processed this run: {processed}", flush=True)

    for idx, row in df.iterrows():
        patch_path = Path(row["patch_npy"])

        if not patch_path.exists():
            raise FileNotFoundError(f"Patch file not found: {patch_path}")

        patch_id = str(row.get("patch_id", patch_path.stem))
        out_path = feature_dir / f"{patch_id}_encoder_features.npz"

        if out_path.exists() and not args.overwrite:
            skipped_existing += 1
            output_rows.append({
                "patch_id": patch_id,
                "scene_id": str(row.get("scene_id", "unknown")),
                "split": str(row.get("split", "unknown")),
                "source_patch_npy": str(patch_path),
                "encoder_feature_npz": str(out_path),
                "tokens_shape": "10x1024",
                "image_tokens_shape": "9x1024",
                "token_grid_shape": "1024x3x3",
            })
            continue

        x = load_patch_as_tensor(patch_path)
        batch_tensors.append(x)
        batch_rows.append(row)

        if len(batch_tensors) >= args.batch_size:
            process_batch(batch_tensors, batch_rows)
            batch_tensors = []
            batch_rows = []

    process_batch(batch_tensors, batch_rows)

    manifest_out = args.output_dir / "encoder_feature_manifest.csv"

    with open(manifest_out, "w", newline="") as f:
        fieldnames = [
            "patch_id",
            "scene_id",
            "split",
            "source_patch_npy",
            "encoder_feature_npz",
            "tokens_shape",
            "image_tokens_shape",
            "token_grid_shape",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n[OK] Encoder feature extraction finished.")
    print(f"[OK] Feature files saved to: {feature_dir}")
    print(f"[OK] Feature manifest saved to: {manifest_out}")
    print(f"[SUMMARY] Processed this run: {processed}")
    print(f"[SUMMARY] Skipped existing: {skipped_existing}")
    print(f"[SUMMARY] Total rows written to manifest: {len(output_rows)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
