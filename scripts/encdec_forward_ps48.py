#!/usr/bin/env python3

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from extract_encoder_features_ps48 import (
    build_prithvi_encoder,
    load_checkpoint_into_encoder,
)

from decoder.segformerhead_like import (
    SegFormerLikeDecoder,
)


# Configuration
MANIFEST_PATH = PROJECT_ROOT / (
    "data/prithvi_patches_48_test/patch_manifest.csv"
)

ENCODER_CHECKPOINT = PROJECT_ROOT / (
    "weights/prithvi_300m_tl_T1_ps48.pt"
)

OUTPUT_DIR = PROJECT_ROOT / (
    "data/prithvi_encdec_ps48_train"
)

FEATURE_DIR = OUTPUT_DIR / "features_npz"

SPLIT = "train"
BATCH_SIZE = 64
NUM_WORKERS = 4
SEED = 0

BLOCK_INDICES = [5, 11, 17, 23]

EMBED_DIM = 256
DENSE_CHANNELS = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Dataset
class TempoPatchDataset(Dataset):

    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        patch_path = Path(row["patch_npy"])

        if not patch_path.is_absolute():
            patch_path = PROJECT_ROOT / patch_path

        patch = np.load(patch_path).astype(np.float32)

        if patch.shape != (6, 48, 48):
            raise ValueError(
                f"Expected (6,48,48), got {patch.shape}: {patch_path}"
            )

        # C × H × W -> C × T × H × W
        patch = torch.from_numpy(patch).unsqueeze(1)

        return {
            "image": patch,
            "patch_id": row["patch_id"],
        }


# SelectIndices

class SelectIndices(nn.Module):

    def __init__(self, encoder, indices):
        super().__init__()

        self.encoder = encoder
        self.indices = indices
        self.outputs = {}
        self.hooks = []

        for index in indices:
            hook = self.encoder.blocks[index].register_forward_hook(
                self._make_hook(index)
            )
            self.hooks.append(hook)

    def _make_hook(self, index):

        def hook(module, inputs, output):
            if isinstance(output, (tuple, list)):
                output = output[0]

            self.outputs[index] = output

        return hook

    def forward(self, x):
        self.outputs.clear()

        # Run Prithvi encoder
        self.encoder(x, mask_ratio=0.0)

        return [
            self.outputs[index]
            for index in self.indices
        ]


# ReshapeTokensToImage
class ReshapeTokensToImage(nn.Module):

    def forward(self, token_outputs):
        feature_maps = []

        for tokens in token_outputs:

            # B × 10 × 1024
            if tokens.shape[1] != 10:
                raise ValueError(
                    f"Expected 10 tokens, got {tokens.shape}"
                )

            # Remove CLS token:
            # B × 10 × 1024 -> B × 9 × 1024
            image_tokens = tokens[:, 1:, :]

            batch_size, _, channels = image_tokens.shape

            # B × 9 × 1024 -> B × 1024 × 3 × 3
            feature_map = image_tokens.reshape(
                batch_size,
                3,
                3,
                channels,
            )

            feature_map = feature_map.permute(
                0,
                3,
                1,
                2,
            ).contiguous()

            feature_maps.append(feature_map)

        return feature_maps


# Encoder–Decoder model
class PrithviSegFormerModel(nn.Module):

    def __init__(
        self,
        encoder,
        decoder,
        block_indices,
    ):
        super().__init__()

        self.block_indices = block_indices

        self.select_indices = SelectIndices(
            encoder=encoder,
            indices=block_indices,
        )

        self.reshape_tokens = ReshapeTokensToImage()

        self.decoder = decoder

    def forward(self, x):

        # Four selected token outputs
        token_outputs = self.select_indices(x)

        # Four B × 1024 × 3 × 3 feature maps
        feature_maps = self.reshape_tokens(token_outputs)

        decoder_inputs = {
            f"block_{index}_token_grid": feature_map
            for index, feature_map in zip(
                self.block_indices,
                feature_maps,
            )
        }

        # B × 64 × 48 × 48
        dense_feature = self.decoder(decoder_inputs)

        return token_outputs, feature_maps, dense_feature


# Save one patch output atomically
def save_output(
    output_path,
    token_outputs,
    feature_maps,
    dense_feature,
    sample_index,
):
    arrays = {
        "dense_feature": (
            dense_feature[sample_index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
    }

    for block_index, tokens, feature_map in zip(
        BLOCK_INDICES,
        token_outputs,
        feature_maps,
    ):
        arrays[f"block_{block_index}_tokens"] = (
            tokens[sample_index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        arrays[f"block_{block_index}_token_grid"] = (
            feature_map[sample_index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    temporary_path = output_path.with_suffix(".tmp")

    with open(temporary_path, "wb") as file:
        np.savez_compressed(file, **arrays)

    temporary_path.replace(output_path)


def main():

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Device: {DEVICE}")
    print(f"[INFO] Selected blocks: {BLOCK_INDICES}")

    # Read generated dataset
    dataframe = pd.read_csv(MANIFEST_PATH)

    dataframe = dataframe[
        dataframe["split"] == SPLIT
    ].copy()

    if "patch_id" not in dataframe.columns:
        dataframe["patch_id"] = dataframe["patch_npy"].apply(
            lambda path: Path(path).stem
        )

    print(f"[INFO] Total train patches: {len(dataframe)}")

    # skip patches whose output files already exist
    pending_rows = []

    for _, row in dataframe.iterrows():
        output_path = FEATURE_DIR / (
            f"{row['patch_id']}_encdec_features.npz"
        )

        if not output_path.exists():
            pending_rows.append(row)

    pending_dataframe = pd.DataFrame(pending_rows)

    print(
        f"[INFO] Already processed: "
        f"{len(dataframe) - len(pending_dataframe)}"
    )

    print(
        f"[INFO] Remaining patches: "
        f"{len(pending_dataframe)}"
    )

    if len(pending_dataframe) == 0:
        print("[OK] All train patches have already been processed.")
        return

    # DataLoader
    dataset = TempoPatchDataset(pending_dataframe)

    data_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    # Backbone
    backbone_args = dict(
        img_size=48,
        num_frames=1,
        in_chans=6,
    )

    encoder = build_prithvi_encoder(**backbone_args)

    encoder = load_checkpoint_into_encoder(
        encoder,
        ENCODER_CHECKPOINT,
    )

    for parameter in encoder.parameters():
        parameter.requires_grad = False

    # Decoder
    decoder_args = dict(
        level_names=[
            f"block_{index}"
            for index in BLOCK_INDICES
        ],
        in_channels=1024,
        embed_dim=EMBED_DIM,
        out_channels=DENSE_CHANNELS,
        target_size=(48, 48),
        l2_normalize=False,
    )

    decoder = SegFormerLikeDecoder(**decoder_args)

    # Necks
    # SelectIndices + ReshapeTokensToImage
    necks = [
        dict(
            name="SelectIndices",
            indices=BLOCK_INDICES,
        ),
        dict(
            name="ReshapeTokensToImage",
        ),
    ]

    print(f"[INFO] Necks: {necks}")

    # Integrated encoder–decoder model
    model = PrithviSegFormerModel(
        encoder=encoder,
        decoder=decoder,
        block_indices=BLOCK_INDICES,
    )

    model.to(DEVICE)
    model.eval()

    # Process train data
    processed = 0

    with torch.inference_mode():

        for batch_index, batch in enumerate(data_loader, start=1):

            images = batch["image"].to(
                DEVICE,
                non_blocking=True,
            )

            token_outputs, feature_maps, dense_feature = model(
                images
            )

            for sample_index, patch_id in enumerate(
                batch["patch_id"]
            ):
                output_path = FEATURE_DIR / (
                    f"{patch_id}_encdec_features.npz"
                )

                save_output(
                    output_path=output_path,
                    token_outputs=token_outputs,
                    feature_maps=feature_maps,
                    dense_feature=dense_feature,
                    sample_index=sample_index,
                )

                processed += 1

            print(
                f"[INFO] Batch {batch_index} finished. "
                f"Processed this run: {processed}",
                flush=True,
            )

    print("\n[OK] Train encoder–decoder processing finished.")
    print(f"[OK] Output directory: {FEATURE_DIR}")
    print(f"[SUMMARY] Processed this run: {processed}")


if __name__ == "__main__":
    main()
