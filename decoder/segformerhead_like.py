#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, padding=0, num_groups=32):
        super().__init__()

        if out_channels < num_groups:
            num_groups = 1

        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.GroupNorm(num_groups=num_groups, num_channels=out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class SegFormerLikeDecoder(nn.Module):
    """
    SegFormer-like feature decoder adapted for Prithvi.
    """

    def __init__(
        self,
        level_names=("block_5", "block_11", "block_17", "final"),
        in_channels=1024,
        embed_dim=256,
        out_channels=64,
        target_size=(48, 48),
        l2_normalize=True,
    ):
        super().__init__()

        self.level_names = list(level_names)
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.out_channels = out_channels
        self.target_size = target_size
        self.l2_normalize = l2_normalize

        # Equivalent to SegFormer MLP projection, but implemented as 1x1 conv
        # because the token grids are already in B x C x H x W format.
        self.proj = nn.ModuleDict({
            name: ConvGNAct(in_channels, embed_dim, kernel_size=1, padding=0)
            for name in self.level_names
        })

        # Fuse projected features from all selected Prithvi levels.
        self.fuse = ConvGNAct(
            in_channels=embed_dim * len(self.level_names),
            out_channels=embed_dim,
            kernel_size=1,
            padding=0,
        )

        # Refine the upsampled dense feature map.
        self.refine = nn.Sequential(
            ConvGNAct(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.Conv2d(embed_dim, out_channels, kernel_size=1),
        )

    def forward(self, feature_dict):
        projected = []

        for name in self.level_names:
            key = f"{name}_token_grid"

            if key not in feature_dict:
                raise KeyError(
                    f"Missing key '{key}' in feature_dict. "
                    f"Available keys: {list(feature_dict.keys())}"
                )

            x = feature_dict[key]

            if x.ndim != 4:
                raise ValueError(f"{key} must be B x C x H x W, got {tuple(x.shape)}")

            if x.shape[1] != self.in_channels:
                raise ValueError(
                    f"{key} expected {self.in_channels} channels, got {x.shape[1]}"
                )

            projected.append(self.proj[name](x))

        # B x (embed_dim * num_levels) x 3 x 3
        x = torch.cat(projected, dim=1)

        # B x embed_dim x 3 x 3
        x = self.fuse(x)

        # B x embed_dim x 48 x 48
        x = F.interpolate(
            x,
            size=self.target_size,
            mode="bilinear",
            align_corners=False,
        )

        # B x out_channels x H x W
        dense_feature = self.refine(x)

        # Optional normalization is useful before clustering / IIC.
        if self.l2_normalize:
            dense_feature = F.normalize(dense_feature, p=2, dim=1)

        return dense_feature
