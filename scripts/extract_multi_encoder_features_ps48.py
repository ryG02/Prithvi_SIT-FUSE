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
    if isinstance(ckpt, dict):
        for key in ["state_dict", "model", "model_state_dict"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def build_prithvi_encoder(img_size=48, num_frames=1, in_chans=6):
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

    return PrithviViT(**kwargs)


def choose_state_mapping(model, state):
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
            "pos_embed was not loaded. Check checkpoint and model input size."
        )

    return model


def load_patch_as_tensor(patch_path):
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
        raise RuntimeError(f"Expected token tensor BxNxD, got {tuple(tokens.shape)}")

    return tokens, aux_outputs


def tokens_to_grid(tokens):
    """
    tokens:
        B x 10 x 1024

    Returns:
        cls_token: B x 1024
        image_tokens: B x 9 x 1024
        token_grid: B x 1024 x 3 x 3
        token_norm_map: B x 3 x 3
    """
    if tokens.ndim != 3:
        raise RuntimeError(f"Expected BxNxD tokens, got {tuple(tokens.shape)}")

    b, n, d = tokens.shape

    if n != 10:
        raise RuntimeError(
            f"Expected 10 tokens for 48x48 single-frame input, got {n}. "
            "Make sure mask_ratio=0.0 is used."
        )

    if d != 1024:
        raise RuntimeError(f"Expected feature dimension 1024, got {d}.")

    cls_token = tokens[:, 0, :]
    image_tokens = tokens[:, 1:, :]

    token_grid = image_tokens.reshape(b, 3, 3, d)
    token_grid = token_grid.permute(0, 3, 1, 2).contiguous()

    token_norm_map = token_grid.norm(dim=1)

    return cls_token, image_tokens, token_grid, token_norm_map


def register_block_hooks(model, block_indices, captured):
    if not hasattr(model, "blocks"):
        raise RuntimeError("Prithvi model does not have attribute `blocks`.")

    num_blocks = len(model.blocks)
    print(f"[INFO] Number of encoder blocks: {num_blocks}")

    hooks = []

    def make_hook(block_idx):
        def hook(module, inputs, output):
            if isinstance(output, torch.Tensor):
                captured[f"block_{block_idx}"] = output
            elif isinstance(output, (tuple, list)) and isinstance(output[0], torch.Tensor):
                captured[f"block_{block_idx}"] = output[0]
            else:
                raise RuntimeError(
                    f"Unsupported output type from block {block_idx}: {type(output)}"
                )
        return hook

    for idx in block_indices:
        if idx < 0 or idx >= num_blocks:
            raise RuntimeError(f"Invalid block index {idx}; model has {num_blocks} blocks.")

        hooks.append(model.blocks[idx].register_forward_hook(make_hook(idx)))
        print(f"[INFO] Registered hook on block {idx}")

    return hooks


def run_forward(model, x):
    try:
        out = model(x, mask_ratio=0.0)
    except TypeError:
        print("[WARN] model(x, mask_ratio=0.0) failed. Falling back to model(x).")
        out = model(x)

    return out


def main():
    parser = argparse.ArgumentParser(
        description="Extract multi-level Prithvi encoder features for 48x48 TEMPO patches."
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
        default=Path("data/prithvi_encoder_ps48_multi"),
    )

    parser.add_argument(
        "--blocks",
        type=str,
        default="5,11,17",
        help="Comma-separated block indices to extract. Default: 5,11,17. Final output is always saved separately.",
    )

    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-patches", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()

    block_indices = [int(x.strip()) for x in args.blocks.split(",") if x.strip()]

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Extracting intermediate blocks: {block_indices}")
    print("[INFO] Final token grid will also be saved.")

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

    captured = {}
    hooks = register_block_hooks(model, block_indices, captured)

    processed = 0
    skipped_existing = 0
    output_rows = []

    batch_tensors = []
    batch_rows = []

    def process_batch(batch_tensors, batch_rows):
        nonlocal processed

        if len(batch_tensors) == 0:
            return

        captured.clear()

        x = torch.stack(batch_tensors, dim=0).to(device)

        print(f"[INFO] Running multi-level batch forward: {tuple(x.shape)}", flush=True)

        with torch.no_grad():
            out = run_forward(model, x)

        final_tokens, aux_outputs = extract_tokens_from_output(out)

        final_tokens_cpu = final_tokens.detach().cpu()
        final_cls, final_image, final_grid, final_norm = tokens_to_grid(final_tokens_cpu)

        block_outputs_cpu = {}

        for block_idx in block_indices:
            key = f"block_{block_idx}"

            if key not in captured:
                raise RuntimeError(f"Hook did not capture output for {key}")

            block_tokens = captured[key].detach().cpu()
            block_cls, block_image, block_grid, block_norm = tokens_to_grid(block_tokens)

            block_outputs_cpu[key] = {
                "tokens": block_tokens,
                "cls_token": block_cls,
                "image_tokens": block_image,
                "token_grid": block_grid,
                "token_norm_map": block_norm,
            }

        aux_cpu = {}
        for k, v in aux_outputs.items():
            aux_cpu[k] = v.detach().cpu()

        for i, row in enumerate(batch_rows):
            patch_path = Path(row["patch_npy"])
            patch_id = str(row.get("patch_id", patch_path.stem))
            scene_id = str(row.get("scene_id", "unknown"))
            split = str(row.get("split", "unknown"))

            out_path = feature_dir / f"{patch_id}_multi_features.npz"

            arrays = {
                "final_tokens": final_tokens_cpu[i].numpy(),                 # 10 x 1024
                "final_cls_token": final_cls[i].numpy(),                    # 1024
                "final_image_tokens": final_image[i].numpy(),               # 9 x 1024
                "final_token_grid": final_grid[i].numpy(),                  # 1024 x 3 x 3
                "final_token_norm_map": final_norm[i].numpy(),              # 3 x 3
                "patch_id": np.array(patch_id),
                "scene_id": np.array(scene_id),
            }

            for block_idx in block_indices:
                key = f"block_{block_idx}"
                arrays[f"{key}_tokens"] = block_outputs_cpu[key]["tokens"][i].numpy()
                arrays[f"{key}_cls_token"] = block_outputs_cpu[key]["cls_token"][i].numpy()
                arrays[f"{key}_image_tokens"] = block_outputs_cpu[key]["image_tokens"][i].numpy()
                arrays[f"{key}_token_grid"] = block_outputs_cpu[key]["token_grid"][i].numpy()
                arrays[f"{key}_token_norm_map"] = block_outputs_cpu[key]["token_norm_map"][i].numpy()

            for k, v in aux_cpu.items():
                arrays[k] = v[i].numpy()

            safe_npz_save(out_path, **arrays)

            output_rows.append({
                "patch_id": patch_id,
                "scene_id": scene_id,
                "split": split,
                "source_patch_npy": str(patch_path),
                "multi_feature_npz": str(out_path),
                "blocks": ",".join(str(x) for x in block_indices),
                "final_token_grid_shape": "1024x3x3",
                "block_token_grid_shape": "1024x3x3",
            })

            processed += 1

        print(f"[INFO] Finished batch. Total processed this run: {processed}", flush=True)

    for _, row in df.iterrows():
        patch_path = Path(row["patch_npy"])

        if not patch_path.exists():
            raise FileNotFoundError(f"Patch file not found: {patch_path}")

        patch_id = str(row.get("patch_id", patch_path.stem))
        out_path = feature_dir / f"{patch_id}_multi_features.npz"

        if out_path.exists() and not args.overwrite:
            skipped_existing += 1
            output_rows.append({
                "patch_id": patch_id,
                "scene_id": str(row.get("scene_id", "unknown")),
                "split": str(row.get("split", "unknown")),
                "source_patch_npy": str(patch_path),
                "multi_feature_npz": str(out_path),
                "blocks": ",".join(str(x) for x in block_indices),
                "final_token_grid_shape": "1024x3x3",
                "block_token_grid_shape": "1024x3x3",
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

    for h in hooks:
        h.remove()

    manifest_out = args.output_dir / "multi_feature_manifest.csv"

    with open(manifest_out, "w", newline="") as f:
        fieldnames = [
            "patch_id",
            "scene_id",
            "split",
            "source_patch_npy",
            "multi_feature_npz",
            "blocks",
            "final_token_grid_shape",
            "block_token_grid_shape",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print("\n[OK] Multi-level encoder feature extraction finished.")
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

