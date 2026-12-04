#!/usr/bin/env python3

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "repos/SIT_FUSE/SIT_FUSE/src"))
from typing import Any, Dict, Optional, Tuple

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F



def import_object(import_path: str):
    module_name, object_name = import_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, object_name)


# ===== SIT-FUSE IID IMPORT PATH BEGIN =====
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SIT_FUSE_SRC = PROJECT_ROOT / "repos" / "SIT_FUSE" / "SIT_FUSE" / "src"

if not (SIT_FUSE_SRC / "sit_fuse" / "losses" / "iid.py").exists():
    matches = list(PROJECT_ROOT.glob("repos/**/sit_fuse/losses/iid.py"))
    if matches:
        SIT_FUSE_SRC = matches[0].parents[2]

for path in [
    PROJECT_ROOT,
    PROJECT_ROOT / "scripts",
    SIT_FUSE_SRC,
]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from sit_fuse.losses.iid import IID_loss
# ===== SIT-FUSE IID IMPORT PATH END =====


class ChildPrototypeHead(nn.Module):

    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()

        self.prototypes = nn.Linear(
            in_dim,
            num_classes,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prototypes(x)


class PriSegfHeirIIC(pl.LightningModule):

    def __init__(
        self,
        yml_conf: Dict[str, Any],
        clust_tree_ckpt: Optional[str] = None,
    ):
        super().__init__()

        self.save_hyperparameters(ignore=["yml_conf"])

        self.yml_conf = yml_conf

        heir_conf = yml_conf["cluster"]["heir"]
        train_conf = heir_conf["training"]
        parent_conf = heir_conf["parent"]

        self.parent_num_classes = int(yml_conf["cluster"]["num_classes"])
        self.num_classes = int(heir_conf["num_classes"])
        self.dense_channels = int(heir_conf.get("dense_channels", 64))

        self.min_samples = int(train_conf.get("min_samples", 1000))
        self.lr = float(train_conf.get("learning_rate", 1e-4))
        self.weight_decay = float(train_conf.get("weight_decay", 1e-4))

        self.gauss_noise_stdev = float(heir_conf.get("gauss_noise_stdev", 0.01))
        self.lambda_iid = float(heir_conf.get("lambda", 2.0))

        self.key: Optional[str] = None

        parent_class_path = parent_conf["class_path"]
        parent_checkpoint = parent_conf["checkpoint"]

        ParentClass = import_object(parent_class_path)

        print(f"[INFO] Loading frozen level-1 parent model:")
        print(f"       class: {parent_class_path}")
        print(f"       ckpt : {parent_checkpoint}")

        # Lightning needs the original __init__ arguments to rebuild
        # the trained level-1 PrithviSegfIIC model from checkpoint.
        model_conf = yml_conf["model"]
        cluster_conf = yml_conf["cluster"]
        parent_train_conf = cluster_conf.get("training", {})

        parent_kwargs = {
            "encoder_checkpoint": model_conf["encoder_checkpoint"],
            "num_classes": int(cluster_conf["num_classes"]),
            "feature_maps": list(cluster_conf["feature_maps"]),
            "gauss_stdev": float(cluster_conf["gauss_noise_stdev"]),
            "lambda_iid": float(cluster_conf["lambda"]),
            "lr": float(parent_train_conf.get("learning_rate", 1e-4)),
            "weight_decay": float(parent_train_conf.get("weight_decay", 1e-4)),
            "embed_dim": int(model_conf.get("embed_dim", 256)),
            "dense_channels": int(model_conf.get("dense_channels", 64)),
            "finetune_encoder": bool(parent_train_conf.get("finetune_encoder", False)),
        }

        # Keep only arguments that exist in the actual parent class signature.
        # This avoids errors if ps48/ps96 class definitions are slightly different.
        valid_parent_args = inspect.signature(ParentClass.__init__).parameters
        parent_kwargs = {
            key: value
            for key, value in parent_kwargs.items()
            if key in valid_parent_args
        }

        print("[INFO] Parent model init kwargs:")
        for key, value in parent_kwargs.items():
            print(f"       {key}: {value}")

        self.pretrained_model = ParentClass.load_from_checkpoint(
            parent_checkpoint,
            map_location="cpu",
            **parent_kwargs,
        )

        self.pretrained_model.eval()

        for param in self.pretrained_model.parameters():
            param.requires_grad = False

        # clust_tree["0"]["-1"] = parent model
        # clust_tree["1"][parent_key] = child head
        self.child_heads = nn.ModuleDict()
        self.clust_tree = {
            "0": {
                "-1": self.pretrained_model,
            },
            "1": self.child_heads,
        }

        self.lab_full: Dict[str, int] = {}
        self.skipped_parent_keys = []

        self.criterion = IID_loss

        if clust_tree_ckpt is not None and Path(clust_tree_ckpt).exists():
            print(f"[INFO] Loading hierarchical child checkpoint: {clust_tree_ckpt}")
            self.load_heir_state_dict(
                torch.load(
                    clust_tree_ckpt,
                    map_location="cpu",
                )
            )

    # Batch utilities
    def _unpack_batch(
        self,
        batch: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:

        x = None
        valid_mask = None

        if isinstance(batch, dict):
            for key in ["x", "image", "images", "patch", "patches", "data", "input", "inputs"]:
                if key in batch:
                    x = batch[key]
                    break

            for key in ["valid_mask", "mask", "pixel_mask", "valid"]:
                if key in batch:
                    valid_mask = batch[key]
                    break

        elif isinstance(batch, (tuple, list)):
            x = batch[0]

            for item in batch[1:]:
                if torch.is_tensor(item):
                    if item.ndim >= 2:
                        valid_mask = item
                        break

        else:
            x = batch

        if x is None:
            raise ValueError("Cannot find input tensor x from batch.")

        if x.ndim == 4:
            x = x.unsqueeze(2)

        if valid_mask is not None:
            if valid_mask.ndim == 4 and valid_mask.shape[1] == 1:
                valid_mask = valid_mask[:, 0]
            elif valid_mask.ndim == 5 and valid_mask.shape[1] == 1:
                valid_mask = valid_mask[:, 0, 0]
            elif valid_mask.ndim == 5 and valid_mask.shape[2] == 1:
                valid_mask = valid_mask[:, 0, 0]

            valid_mask = valid_mask.bool()

        return x, valid_mask

    def _make_default_valid_mask(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        If no valid_mask is provided, create a full valid mask.
        """

        batch_size = x.shape[0]
        height = x.shape[-2]
        width = x.shape[-1]

        return torch.ones(
            batch_size,
            height,
            width,
            dtype=torch.bool,
            device=x.device,
        )

    def _prepare_valid_mask(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if valid_mask is None:
            return self._make_default_valid_mask(x)

        valid_mask = valid_mask.to(
            device=x.device,
            dtype=torch.bool,
        )

        if valid_mask.shape[-2:] != x.shape[-2:]:
            valid_mask = F.interpolate(
                valid_mask.float().unsqueeze(1),
                size=x.shape[-2:],
                mode="nearest",
            )[:, 0].bool()

        return valid_mask

    # Parent feature extraction
    @torch.no_grad()
    def _extract_dense_feature_and_parent_logits(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        self.pretrained_model.eval()

        feature_output = self.pretrained_model.pretrained_model(x)

        if isinstance(feature_output, (tuple, list)):
            dense_feature = feature_output[-1]
        else:
            dense_feature = feature_output

        parent_logits = self.pretrained_model.mlp_head(dense_feature)

        return dense_feature.detach(), parent_logits.detach()

    @torch.no_grad()
    def _get_parent_prediction(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dense_feature, parent_logits = self._extract_dense_feature_and_parent_logits(x)

        parent_probabilities = F.softmax(
            parent_logits.float(),
            dim=1,
        )

        parent_confidence, parent_ids = torch.max(
            parent_probabilities,
            dim=1,
        )

        return dense_feature, parent_logits, parent_ids, parent_confidence

    # Label generation / parent cluster counting
    @torch.no_grad()
    def generate_label_set(
        self,
        dataloader,
        max_batches: Optional[int] = None,
    ) -> Dict[str, int]:

        self.eval()

        counts = torch.zeros(
            self.parent_num_classes,
            dtype=torch.long,
            device=self.device,
        )

        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            x, valid_mask = self._unpack_batch(batch)

            x = x.to(
                device=self.device,
                dtype=torch.float32,
                non_blocking=True,
            )

            valid_mask = self._prepare_valid_mask(
                x=x,
                valid_mask=valid_mask,
            )

            _, _, parent_ids, _ = self._get_parent_prediction(x)

            valid_parent_ids = parent_ids[valid_mask]

            if valid_parent_ids.numel() == 0:
                continue

            batch_counts = torch.bincount(
                valid_parent_ids.reshape(-1),
                minlength=self.parent_num_classes,
            )

            counts += batch_counts

        self.lab_full = {
            str(i): int(counts[i].detach().cpu().item())
            for i in range(self.parent_num_classes)
            if int(counts[i].detach().cpu().item()) > 0
        }

        print("[INFO] Parent cluster pixel counts:")
        for key, value in sorted(
            self.lab_full.items(),
            key=lambda item: int(item[0]),
        ):
            print(f"       parent {key}: {value}")

        return self.lab_full

    # Child head management
    def add_child_head(
        self,
        key: str,
    ):
        key = str(key)

        if key not in self.child_heads:
            self.child_heads[key] = ChildPrototypeHead(
                in_dim=self.dense_channels,
                num_classes=self.num_classes,
            )

        self.set_active_key(key)

    def set_active_key(
        self,
        key: str,
    ):
        key = str(key)
        self.key = key

        for child_key, child_head in self.child_heads.items():
            if child_key == key:
                child_head.train()
                for param in child_head.parameters():
                    param.requires_grad = True
            else:
                child_head.eval()
                for param in child_head.parameters():
                    param.requires_grad = False

        self.pretrained_model.eval()

        for param in self.pretrained_model.parameters():
            param.requires_grad = False

    def freeze_child_head(
        self,
        key: str,
    ):
        key = str(key)

        if key in self.child_heads:
            self.child_heads[key].eval()

            for param in self.child_heads[key].parameters():
                param.requires_grad = False

    # Child branch / child-level IID loss
    def _child_probabilities_for_key(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
        key: str,
        parent_ids: torch.Tensor,
        perturb: bool = False,
    ) -> Optional[torch.Tensor]:

        key = str(key)

        if key not in self.child_heads:
            return None

        dense_feature, _, _, _ = self._get_parent_prediction(x)

        if perturb:
            noise = torch.randn_like(dense_feature) * self.gauss_noise_stdev
            dense_feature = dense_feature + noise

        flat_feature = dense_feature.permute(0, 2, 3, 1).reshape(
            -1,
            dense_feature.shape[1],
        )

        flat_parent_ids = parent_ids.reshape(-1)
        flat_valid_mask = valid_mask.reshape(-1)

        selected_mask = (
            (flat_parent_ids == int(key))
            & flat_valid_mask
        )

        if selected_mask.sum() < 2:
            return None

        selected_feature = flat_feature[selected_mask]

        child_logits = self.child_heads[key](selected_feature)

        child_probabilities = F.softmax(
            child_logits.float(),
            dim=1,
        )

        return child_probabilities

    def _compute_child_loss(
        self,
        batch: Any,
    ) -> Optional[torch.Tensor]:
        if self.key is None:
            raise RuntimeError("self.key is None. Call set_active_key(key) before training.")

        x, valid_mask = self._unpack_batch(batch)

        x = x.to(
            device=self.device,
            dtype=torch.float32,
            non_blocking=True,
        )

        valid_mask = self._prepare_valid_mask(
            x=x,
            valid_mask=valid_mask,
        )

        with torch.no_grad():
            _, _, parent_ids, _ = self._get_parent_prediction(x)

        y1 = self._child_probabilities_for_key(
            x=x,
            valid_mask=valid_mask,
            key=self.key,
            parent_ids=parent_ids,
            perturb=False,
        )

        y2 = self._child_probabilities_for_key(
            x=x,
            valid_mask=valid_mask,
            key=self.key,
            parent_ids=parent_ids,
            perturb=True,
        )

        if y1 is None or y2 is None:
            return None

        loss, loss_no_lamb = self.criterion(
            y1,
            y2,
            lamb=self.lambda_iid,
        )

        return loss

    def training_step(
        self,
        batch: Any,
        batch_idx: int,
    ):
        loss = self._compute_child_loss(batch)

        if loss is None:
            return None

        self.log(
            "train_child_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        return loss

    def validation_step(
        self,
        batch: Any,
        batch_idx: int,
    ):
        loss = self._compute_child_loss(batch)

        if loss is None:
            return None

        self.log(
            "val_child_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        return loss

    # Hierarchical forward / prediction
    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        return_embed: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Hierarchical prediction.

        Returns:
            parent_probabilities
            parent_ids
            parent_confidence
            hierarchical_ids
            hierarchical_confidence
            dense_feature, optional
        """

        if x.ndim == 4:
            x = x.unsqueeze(2)

        x = x.to(
            device=self.device,
            dtype=torch.float32,
        )

        valid_mask = self._prepare_valid_mask(
            x=x,
            valid_mask=valid_mask,
        )

        dense_feature, parent_logits, parent_ids, parent_confidence = self._get_parent_prediction(x)

        parent_probabilities = F.softmax(
            parent_logits.float(),
            dim=1,
        )

        # if no child head exists, keep parent-level label space offset.
        hierarchical_ids = parent_ids.long() * self.num_classes
        hierarchical_confidence = parent_confidence.float().clone()

        flat_feature = dense_feature.permute(0, 2, 3, 1).reshape(
            -1,
            dense_feature.shape[1],
        )

        flat_parent_ids = parent_ids.reshape(-1)
        flat_valid_mask = valid_mask.reshape(-1)

        flat_hier_ids = hierarchical_ids.reshape(-1)
        flat_hier_conf = hierarchical_confidence.reshape(-1)

        for key, child_head in self.child_heads.items():
            selected_mask = (
                (flat_parent_ids == int(key))
                & flat_valid_mask
            )

            if selected_mask.sum() == 0:
                continue

            selected_feature = flat_feature[selected_mask]

            child_logits = child_head(selected_feature)
            child_probabilities = F.softmax(
                child_logits.float(),
                dim=1,
            )

            child_confidence, child_ids = torch.max(
                child_probabilities,
                dim=1,
            )

            flat_hier_ids[selected_mask] = (
                int(key) * self.num_classes
                + child_ids.long()
            )

            flat_hier_conf[selected_mask] = child_confidence.float()

        hierarchical_ids = flat_hier_ids.reshape_as(parent_ids)
        hierarchical_confidence = flat_hier_conf.reshape_as(parent_confidence)

        hierarchical_ids = torch.where(
            valid_mask,
            hierarchical_ids,
            torch.full_like(hierarchical_ids, -1),
        )

        hierarchical_confidence = torch.where(
            valid_mask,
            hierarchical_confidence,
            torch.full_like(hierarchical_confidence, -1.0),
        )

        output = {
            "parent_probabilities": parent_probabilities,
            "parent_ids": parent_ids,
            "parent_confidence": parent_confidence,
            "hierarchical_ids": hierarchical_ids,
            "hierarchical_confidence": hierarchical_confidence,
        }

        if return_embed:
            output["dense_feature"] = dense_feature

        return output

    def predict_step(
        self,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ):
        x, valid_mask = self._unpack_batch(batch)

        x = x.to(
            device=self.device,
            dtype=torch.float32,
            non_blocking=True,
        )

        if valid_mask is not None:
            valid_mask = valid_mask.to(
                device=self.device,
                non_blocking=True,
            )

        return self.forward(
            x=x,
            valid_mask=valid_mask,
            return_embed=False,
        )

    # Optimizer
    def configure_optimizers(self):
        if self.key is None:
            raise RuntimeError("No active child key. Call set_active_key(key) before trainer.fit().")

        key = str(self.key)

        if key not in self.child_heads:
            raise RuntimeError(f"Active child key {key} is not in child_heads.")

        params = [
            param
            for param in self.child_heads[key].parameters()
            if param.requires_grad
        ]

        if len(params) == 0:
            raise RuntimeError(f"No trainable parameters for child head {key}.")

        optimizer = torch.optim.AdamW(
            params,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        return optimizer

    # Save / load hierarchical checkpoint
    def export_heir_state_dict(self) -> Dict[str, Any]:
        state_dict = {
            "1": {},
            "labels": self.lab_full,
            "skipped_parent_keys": self.skipped_parent_keys,
            "parent_num_classes": self.parent_num_classes,
            "child_num_classes": self.num_classes,
            "dense_channels": self.dense_channels,
        }

        for key, child_head in self.child_heads.items():
            state_dict["1"][key] = {
                "model": child_head.state_dict(),
            }

        return state_dict

    def load_heir_state_dict(
        self,
        state_dict: Dict[str, Any],
    ):
        self.lab_full = state_dict.get("labels", {})
        self.skipped_parent_keys = state_dict.get("skipped_parent_keys", [])

        child_state = state_dict.get("1", {})

        for key, value in child_state.items():
            if key not in self.child_heads:
                self.child_heads[key] = ChildPrototypeHead(
                    in_dim=self.dense_channels,
                    num_classes=self.num_classes,
                )

            self.child_heads[key].load_state_dict(value["model"])

            self.child_heads[key].eval()

            for param in self.child_heads[key].parameters():
                param.requires_grad = False

# Saves only level-2 child heads and label/count information.
def get_state_dict(
    clust_tree,
    lab_full,
):

    state_dict = {
        "1": {},
        "labels": lab_full,
    }

    for key, child_head in clust_tree["1"].items():
        if child_head is not None:
            state_dict["1"][key] = {
                "model": child_head.state_dict(),
            }

    return state_dict
