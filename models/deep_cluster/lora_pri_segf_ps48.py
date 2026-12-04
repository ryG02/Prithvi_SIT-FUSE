import loralib as lora
import torch
from torch import nn

from models.deep_cluster.pri_segf_iic_ps48 import PrithviSegfIIC as BasePrithviSegfIIC


class PrithviSegfIIC(BasePrithviSegfIIC):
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
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        lora_last_n=6,
    ):
        if finetune_encoder:
            raise ValueError("LoRA-only requires finetune_encoder=False")

        super().__init__(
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

        encoder = self.pretrained_model.select_indices.encoder
        if not 1 <= lora_last_n <= len(encoder.blocks):
            raise ValueError("Invalid lora_last_n")

        # LoRA on Q and V in the last Transformer blocks
        for block in encoder.blocks[-lora_last_n:]:
            qkv = block.attn.qkv
            if not isinstance(qkv, nn.Linear) or qkv.out_features != 3 * qkv.in_features:
                raise TypeError("Expected a fused qkv linear layer")

            qkv_lora = lora.MergedLinear(
                qkv.in_features,
                qkv.out_features,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                enable_lora=[True, False, True],
                merge_weights=False,
                bias=qkv.bias is not None,
            ).to(device=qkv.weight.device, dtype=qkv.weight.dtype)

            with torch.no_grad():
                qkv_lora.weight.copy_(qkv.weight)
                if qkv.bias is not None:
                    qkv_lora.bias.copy_(qkv.bias)

            block.attn.qkv = qkv_lora

        lora.mark_only_lora_as_trainable(encoder)
        self.save_hyperparameters()

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        encoder = self.pretrained_model.select_indices.encoder
        for module in encoder.modules():
            if isinstance(module, lora.MergedLinear):
                module.train()

    def configure_optimizers(self):
        encoder = self.pretrained_model.select_indices.encoder
        lora.mark_only_lora_as_trainable(encoder)
        return super().configure_optimizers()
