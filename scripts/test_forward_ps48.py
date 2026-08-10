#!/usr/bin/env python3

from pathlib import Path
import argparse
import inspect
import sys

import numpy as np
import pandas as pd
import torch


def import_prithvi_vit():
    try:
        from terratorch.models.backbones.prithvi_mae import PrithviViT
        return PrithviViT
    except Exception as e:
        raise ImportError(
            "Could not import PrithviViT from terratorch. "
            "Make sure the Prithvi/TerraTorch environment is activated."
        ) from e


def get_state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ["state_dict", "model", "model_state_dict"]:
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def build_prithvi_encoder(img_size=48, num_frames=1, in_chans=6):
    """
    Build a PrithviViT encoder configured for single-frame 48x48 TEMPO-6 input.

    Target input shape:
      B x 6 x 1 x 48 x 48
    """
    PrithviViT = import_prithvi_vit()
    sig = inspect.signature(PrithviViT)
    params = sig.parameters

    candidate_kwargs = {
        "img_size": img_size,
        "input_size": [num_frames, img_size, img_size],
        "patch_size": 16,
        "in_chans": in_chans,
        "num_frames": num_frames,
        "tubelet_size": 1,
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "mlp_ratio": 4.0,
    }

    kwargs = {}

    for k, v in candidate_kwargs.items():
        if k in params:
            kwargs[k] = v

    print("[INFO] PrithviViT constructor:")
    print(sig)
    print("[INFO] Using constructor kwargs:")
    print(kwargs)

    try:
        model = PrithviViT(**kwargs)
    except Exception as e:
        print("\n[ERROR] Failed to build PrithviViT with the inferred kwargs.")
        print("Please run this command and send the output:")
        print("python - <<'PY'")
        print("import inspect")
        print("from terratorch.models.backbones.prithvi_mae import PrithviViT")
        print("print(inspect.signature(PrithviViT))")
        print("PY")
        raise e

    return model


def choose_best_state_mapping(model, state):
    """
    Check whether checkpoint keys should be used directly or with 'encoder.' stripped.
    """
    model_sd = model.state_dict()

    raw = dict(state)

    stripped_encoder = {}
    for k, v in state.items():
        if k.startswith("encoder."):
            stripped_encoder[k[len("encoder."):]] = v

    candidates = {
        "raw": raw,
        "strip_encoder_prefix": stripped_encoder,
    }

    best_name = None
    best_mapped = None
    best_count = -1

    for name, cand in candidates.items():
        count = 0
        for k, v in cand.items():
            if k in model_sd and hasattr(v, "shape") and tuple(model_sd[k].shape) == tuple(v.shape):
                count += 1

        print(f"[INFO] Mapping candidate '{name}' matched {count} tensors.")
        if count > best_count:
            best_count = count
            best_name = name
            best_mapped = cand

    print(f"[INFO] Selected checkpoint key mapping: {best_name}")
    return best_mapped


def load_prithvi_checkpoint(model, ckpt_path):
    print(f"[INFO] Loading checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = get_state_dict(ckpt)

    mapped = choose_best_state_mapping(model, state)
    model_sd = model.state_dict()

    loadable = {}
    skipped_shape = []

    for k, v in mapped.items():
        if k in model_sd and hasattr(v, "shape"):
            if tuple(model_sd[k].shape) == tuple(v.shape):
                loadable[k] = v
            else:
                skipped_shape.append((k, tuple(v.shape), tuple(model_sd[k].shape)))

    msg = model.load_state_dict(loadable, strict=False)

    print(f"[OK] Loaded {len(loadable)} tensors into Prithvi model.")
    print(f"[INFO] Missing keys count: {len(msg.missing_keys)}")
    print(f"[INFO] Unexpected keys count: {len(msg.unexpected_keys)}")

    important_keys = [
        "pos_embed",
        "patch_embed.proj.weight",
        "patch_embed.proj.bias",
    ]

    print("\n[INFO] Important loaded keys:")
    for k in important_keys:
        if k in loadable:
            print(f"  {k}: {tuple(loadable[k].shape)}")
        else:
            print(f"  {k}: NOT LOADED")

    if skipped_shape:
        print("\n[WARN] Some tensors were skipped because of shape mismatch.")
        for k, ckpt_shape, model_shape in skipped_shape[:20]:
            print(f"  {k}: ckpt {ckpt_shape} vs model {model_shape}")

    if "pos_embed" not in loadable:
        print("\n[ERROR] pos_embed was not loaded. This usually means the model was not built with img_size=48 and num_frames=1.")
        print("[ERROR] Check the model's pos_embed shape:")
        if "pos_embed" in model_sd:
            print("  model.pos_embed:", tuple(model_sd["pos_embed"].shape))
        raise RuntimeError("Adapted positional embedding was not loaded.")

    return model


def load_one_patch_from_manifest(manifest_path):
    df = pd.read_csv(manifest_path)

    if len(df) == 0:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")

    row = df.iloc[0]
    patch_path = Path(row["patch_npy"])

    patch = np.load(patch_path)

    print(f"[INFO] Patch file: {patch_path}")
    print(f"[INFO] Patch shape from npy: {patch.shape}")

    if patch.shape != (6, 48, 48):
        raise RuntimeError(
            f"Expected patch shape (6, 48, 48), got {patch.shape}. "
            "Make sure this is the 48x48 patch output."
        )

    x = torch.from_numpy(patch).float()

    # C x H x W -> B x C x T x H x W
    x = x.unsqueeze(0).unsqueeze(2)

    print(f"[INFO] Tensor shape for Prithvi encoder: {tuple(x.shape)}")

    return x, patch_path


def summarize_output(obj, name="output"):
    if isinstance(obj, torch.Tensor):
        print(f"[INFO] {name}: Tensor shape={tuple(obj.shape)}, dtype={obj.dtype}")
    elif isinstance(obj, dict):
        print(f"[INFO] {name}: dict with keys={list(obj.keys())}")
        for k, v in obj.items():
            summarize_output(v, name=f"{name}.{k}")
    elif isinstance(obj, (list, tuple)):
        print(f"[INFO] {name}: {type(obj).__name__} length={len(obj)}")
        for i, v in enumerate(obj):
            summarize_output(v, name=f"{name}[{i}]")
    else:
        print(f"[INFO] {name}: {type(obj)}")


def forward_model(model, x):
    model.eval()

    with torch.no_grad():
        try:
            print("[INFO] Trying forward with mask_ratio=0.0")
            out = model(x, mask_ratio=0.0)
            return out
        except TypeError:
            print("[WARN] model(x, mask_ratio=0.0) failed; falling back to model(x)")
            out = model(x)
            return out

def main():
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--img-size", type=int, default=48)
    parser.add_argument("--num-frames", type=int, default=1)
    parser.add_argument("--in-chans", type=int, default=6)

    args = parser.parse_args()

    model = build_prithvi_encoder(
        img_size=args.img_size,
        num_frames=args.num_frames,
        in_chans=args.in_chans,
    )

    model = load_prithvi_checkpoint(model, args.ckpt)

    x, patch_path = load_one_patch_from_manifest(args.manifest)

    print("\n[INFO] Running Prithvi encoder forward test...")
    out = forward_model(model, x)

    print("\n[OK] Prithvi encoder forward succeeded.")
    summarize_output(out)

    print("\n[SUMMARY]")
    print(f"Patch file: {patch_path}")
    print(f"Input tensor: {tuple(x.shape)}")
    print("Expected token grid for 48x48 single frame: 1 x 3 x 3 = 9 image tokens")
    print("Adapted pos_embed length: 1 CLS + 9 image tokens = 10")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
