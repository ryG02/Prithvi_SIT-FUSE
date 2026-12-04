#!/usr/bin/env python3

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Any, Dict

import pytorch_lightning as pl
import torch
import yaml

from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelSummary,
)
from pytorch_lightning.strategies import DDPStrategy

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "repos/SIT_FUSE/SIT_FUSE/src"))

# ===== SIT-FUSE IID IMPORT PATH BEGIN =====
PROJECT_ROOT = Path(__file__).resolve().parents[1]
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


from models.deep_cluster.pri_segf_heir_iic import PriSegfHeirIIC


def read_yaml_local(yaml_path: str) -> Dict[str, Any]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def import_object(import_path: str):
    module_name, object_name = import_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, object_name)


def build_datamodule(yml_conf: Dict[str, Any]):

    data_conf = yml_conf["data"]
    heir_train_conf = yml_conf["cluster"]["heir"]["training"]

    datamodule_class_path = data_conf["datamodule_class"]
    DataModuleClass = import_object(datamodule_class_path)

    batch_size = int(heir_train_conf["batch_size"])
    num_workers = int(data_conf.get("num_loader_workers", 4))

    constructor_attempts = [
        lambda: DataModuleClass(yml_conf),
        lambda: DataModuleClass(yml_conf=yml_conf),
        lambda: DataModuleClass(
            yml_conf,
            batch_size=batch_size,
            num_workers=num_workers,
        ),
        lambda: DataModuleClass(
            yml_conf=yml_conf,
            batch_size=batch_size,
            num_workers=num_workers,
        ),
    ]

    last_error = None

    for constructor in constructor_attempts:
        try:
            datamodule = constructor()
            return datamodule
        except TypeError as error:
            last_error = error

    raise TypeError(
        "Could not initialize datamodule. "
        "Please check data.datamodule_class and constructor arguments."
    ) from last_error


def setup_datamodule(datamodule):
    if hasattr(datamodule, "setup"):
        try:
            datamodule.setup("fit")
        except TypeError:
            datamodule.setup()

    return datamodule


def get_trainer(
    yml_conf: Dict[str, Any],
    save_dir: Path,
):
    train_conf = yml_conf["cluster"]["heir"]["training"]

    accelerator = train_conf.get("accelerator", "gpu")
    devices = train_conf.get("devices", 1)
    precision = train_conf.get("precision", "32")
    max_epochs = int(train_conf.get("epochs", 10))
    gradient_clip_val = float(train_conf.get("gradient_clip_val", 0.0))
    limit_train_batches = train_conf.get("limit_train_batches", 100)

    lr_monitor = LearningRateMonitor(logging_interval="step")
    model_summary = ModelSummary(max_depth=2)

    strategy = "auto"

    try:
        devices_int = int(devices)
        if devices_int > 1:
            strategy = DDPStrategy(find_unused_parameters=True)
    except Exception:
        strategy = "auto"

    trainer = pl.Trainer(
        default_root_dir=str(save_dir),
        enable_checkpointing=False,
        accelerator=accelerator,
        devices=devices,
        strategy=strategy,
        precision=precision,
        max_epochs=max_epochs,
        callbacks=[
            lr_monitor,
            model_summary,
        ],
        gradient_clip_val=gradient_clip_val,
        limit_train_batches=limit_train_batches,
        log_every_n_steps=10,
    )

    return trainer


def save_heir_checkpoint(
    model: PriSegfHeirIIC,
    save_path: Path,
):
    save_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        model.export_heir_state_dict(),
        save_path,
    )

    print(f"[OK] Saved hierarchical checkpoint: {save_path}")


def run_heir_training(
    yaml_path: str,
    retrain_parent: str | None = None,
):
    yml_conf = read_yaml_local(yaml_path)

    save_dir = PROJECT_ROOT / yml_conf["output"]["out_dir"] / "full_model_heir"
    save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    heir_ckpt_path = save_dir / "heir_fc.ckpt"

    datamodule = build_datamodule(yml_conf)
    datamodule = setup_datamodule(datamodule)

    clust_tree_ckpt = str(heir_ckpt_path) if heir_ckpt_path.exists() else None

    model = PriSegfHeirIIC(
        yml_conf=yml_conf,
        clust_tree_ckpt=clust_tree_ckpt,
    )

    train_conf = yml_conf["cluster"]["heir"]["training"]

    accelerator = train_conf.get("accelerator", "gpu")

    device = torch.device(
        "cuda"
        if accelerator == "gpu" and torch.cuda.is_available()
        else "cpu"
    )

    model = model.to(device)

    # generate parent cluster counts from train split
    if len(model.lab_full) == 0:
        print("[INFO] Generating parent cluster pixel counts from train split...")

        model.generate_label_set(
            dataloader=datamodule.train_dataloader(),
            max_batches=train_conf.get("label_count_max_batches", None),
        )

        save_heir_checkpoint(
            model=model,
            save_path=heir_ckpt_path,
        )

    min_samples = int(train_conf.get("min_samples", 1000))

    eligible_keys = [
        key
        for key, count in model.lab_full.items()
        if int(count) > min_samples
    ]

    skipped_keys = [
        key
        for key, count in model.lab_full.items()
        if int(count) <= min_samples
    ]

    model.skipped_parent_keys = skipped_keys

    print("\n[INFO] Hierarchical training rule:")
    print(f"       train child head if parent pixel count > {min_samples}")

    print("\n[INFO] Eligible parent clusters:")
    for key in sorted(eligible_keys, key=lambda item: int(item)):
        print(f"       parent {key}: {model.lab_full[key]} pixels")

    print("\n[INFO] Skipped parent clusters:")
    for key in sorted(skipped_keys, key=lambda item: int(item)):
        print(f"       parent {key}: {model.lab_full[key]} pixels")

    if retrain_parent is not None and retrain_parent not in {str(x) for x in eligible_keys}:
        raise ValueError(f"Parent {retrain_parent} is not eligible for child-head training")

    # train one child head for each eligible parent cluster
    for index, key in enumerate(
        sorted(eligible_keys, key=lambda item: int(item)),
        start=1,
    ):
        key = str(key)

        if key in model.child_heads:
            if key != retrain_parent:
                print(f"[SKIP] Child head for parent {key} already exists.")
                continue
            print(f"[RETRAIN] Reinitialize unfinished child head for parent {key}")
            del model.child_heads[key]

        print("\n" + "=" * 80)
        print(f"[INFO] Training child head {index} / {len(eligible_keys)}")
        print(f"       parent cluster: {key}")
        print(f"       parent pixels : {model.lab_full[key]}")
        print("=" * 80)

        model.add_child_head(key)
        model.set_active_key(key)

        trainer = get_trainer(
            yml_conf=yml_conf,
            save_dir=save_dir,
        )

        save_heir_checkpoint(
            model=model,
            save_path=heir_ckpt_path,
        )

        trainer.fit(
            model,
            datamodule=datamodule,
        )

        model.freeze_child_head(key)

        save_heir_checkpoint(
            model=model,
            save_path=heir_ckpt_path,
        )

    save_heir_checkpoint(
        model=model,
        save_path=heir_ckpt_path,
    )

    print("\n[OK] Finished hierarchical child-head training.")
    print(f"[OK] Final checkpoint: {heir_ckpt_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-y",
        "--yaml",
        required=True,
        help="YAML config file for Prithvi-SegFormer hierarchical IIC.",
    )

    parser.add_argument(
        "--retrain-parent", type=str, default=None,
        help="Parent ID whose interrupted child head must be retrained.",
    )
    args = parser.parse_args()

    run_heir_training(args.yaml, retrain_parent=args.retrain_parent)


if __name__ == "__main__":
    main()
