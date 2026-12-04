import argparse
from pathlib import Path

import torch

import generate_outputs as original


def get_model(yml_conf, patch_size, checkpoint_path, device):
    if patch_size == 48:
        from models.deep_cluster.lora_pri_segf_ps48 import PrithviSegfIIC
    elif patch_size == 96:
        from models.deep_cluster.lora_pri_segf_ps96 import PrithviSegfIIC
    else:
        raise ValueError("Only patch sizes 48 and 96 are supported")

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = original.PROJECT_ROOT / checkpoint_path

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    lora_keys = [key for key in state_dict if key.endswith("lora_A")]
    if not lora_keys:
        raise ValueError("Checkpoint does not contain LoRA parameters")

    hparams = checkpoint.get("hyper_parameters", {})
    lora_conf = yml_conf.get("lora", {})
    lora_args = {
        key: hparams.get(key, lora_conf.get(key, default))
        for key, default in {
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "lora_last_n": 6,
        }.items()
    }

    model = PrithviSegfIIC(
        encoder_checkpoint=yml_conf["model"]["encoder_checkpoint"],
        num_classes=yml_conf["cluster"]["num_classes"],
        feature_maps=yml_conf["cluster"]["feature_maps"],
        gauss_stdev=yml_conf["cluster"]["gauss_noise_stdev"],
        lambda_iid=yml_conf["cluster"]["lambda"],
        embed_dim=yml_conf["model"]["embed_dim"],
        dense_channels=yml_conf["model"]["dense_channels"],
        lr=yml_conf["cluster"]["training"]["learning_rate"],
        weight_decay=yml_conf["cluster"]["training"]["weight_decay"],
        finetune_encoder=False,
        **lora_args,
    )

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    print(f"[OK] Loaded LoRA checkpoint: {checkpoint_path}")
    print(f"[INFO] LoRA layers loaded: {len(lora_keys)}")
    return model


original.get_model = get_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-y", "--yaml", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--patch-size", type=int, choices=[48, 96], required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    original.predict_outside(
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
