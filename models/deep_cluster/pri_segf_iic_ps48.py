import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "repos/SIT_FUSE/SIT_FUSE/src"))

from extract_encoder_features_ps48 import (
    build_prithvi_encoder,
    load_checkpoint_into_encoder,
)

from encdec_forward_ps48 import (
    PrithviSegFormerModel,
)

from decoder.segformerhead_like import (
    SegFormerLikeDecoder,
)

from sit_fuse.losses.iid import IID_loss


class PrithviSegfIIC(pl.LightningModule):

    def __init__(
        self,
        encoder_checkpoint,
        num_classes,
        feature_maps,
        gauss_stdev,
        lambda_iid,
        embed_dim=256,
        dense_channels=64,
        lr=1e-4,
        weight_decay=1e-4,
        finetune_encoder=False,
    ):

        super().__init__()

        self.num_classes = num_classes
        self.feature_maps = feature_maps
        self.gauss_stdev = gauss_stdev
        self.lambda_iid = lambda_iid
        self.lr = lr
        self.weight_decay = weight_decay
        self.finetune_encoder = finetune_encoder

        # Prithvi encoder
        encoder = build_prithvi_encoder(
            img_size=48,
            num_frames=1,
            in_chans=6,
        )

        encoder_checkpoint = Path(
            encoder_checkpoint
        )

        if not encoder_checkpoint.is_absolute():
            encoder_checkpoint = (
                PROJECT_ROOT
                / encoder_checkpoint
            )

        encoder = load_checkpoint_into_encoder(
            encoder,
            encoder_checkpoint,
        )

        # SegFormer-like decoder
        decoder = SegFormerLikeDecoder(
            level_names=[
                f"block_{index}"
                for index in feature_maps
            ],
            in_channels=1024,
            embed_dim=embed_dim,
            out_channels=dense_channels,
            target_size=(48, 48),
            l2_normalize=False,
        )

        # Integrated encoder-decoder
        self.pretrained_model = PrithviSegFormerModel(
            encoder=encoder,
            decoder=decoder,
            block_indices=feature_maps,
        )

        # IIC cluster head
        self.mlp_head = nn.Conv2d(
            in_channels=dense_channels,
            out_channels=num_classes,
            kernel_size=1,
        )

    def forward(self, x):

        _, _, dense_feature = (
            self.pretrained_model(x)
        )

        return self.mlp_head(
            dense_feature
        )

    def compute_loss(self, batch, stage):

        images = batch["image"]

        valid_mask = batch[
            "valid_mask"
        ].bool()

        # Branch 1: original feature maps
        _, feature_maps, dense_feature = (
            self.pretrained_model(images)
        )

        # Branch 2: noisy feature maps
        noisy_feature_maps = [
            feature_map
            + self.gauss_stdev
            * torch.randn_like(feature_map)
            for feature_map in feature_maps
        ]

        noisy_inputs = {
            f"block_{index}_token_grid": feature_map
            for index, feature_map in zip(
                self.feature_maps,
                noisy_feature_maps,
            )
        }

        noisy_dense_feature = (
            self.pretrained_model
            .decoder(noisy_inputs)
        )

        # Shared IIC head
        x_out = self.mlp_head(
            dense_feature
        )

        x_tf_out = self.mlp_head(
            noisy_dense_feature
        )

        x_out = F.softmax(
            x_out.float(),
            dim=1,
        )

        x_tf_out = F.softmax(
            x_tf_out.float(),
            dim=1,
        )

        # B × K × H × W
        # -> B × H × W × K
        x_out = x_out.permute(
            0,
            2,
            3,
            1,
        )

        x_tf_out = x_tf_out.permute(
            0,
            2,
            3,
            1,
        )

        # Keep valid pixels only:
        # N × K
        x_out = x_out[
            valid_mask
        ]

        x_tf_out = x_tf_out[
            valid_mask
        ]

        loss, loss_no_lamb = IID_loss(
            x_out,
            x_tf_out,
            lamb=self.lambda_iid,
        )

        self.log(
            f"{stage}_loss",
            loss,
            on_step=stage == "train",
            on_epoch=True,
            prog_bar=True,
            batch_size=images.shape[0],
        )

        self.log(
            f"{stage}_loss_no_lamb",
            loss_no_lamb,
            on_step=False,
            on_epoch=True,
            batch_size=images.shape[0],
        )

        return loss

    def training_step(
        self,
        batch,
        batch_idx,
    ):

        return self.compute_loss(
            batch,
            "train",
        )

    def validation_step(
        self,
        batch,
        batch_idx,
    ):

        return self.compute_loss(
            batch,
            "val",
        )

    def on_train_epoch_start(self):

        if not self.finetune_encoder:
            (
                self.pretrained_model
                .select_indices
                .encoder
                .eval()
            )

    def on_validation_epoch_start(self):

        (
            self.pretrained_model
            .select_indices
            .encoder
            .eval()
        )

    def configure_optimizers(self):

        parameters = [
            parameter
            for parameter in self.parameters()
            if parameter.requires_grad
        ]

        optimizer = torch.optim.AdamW(
            parameters,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        return optimizer
