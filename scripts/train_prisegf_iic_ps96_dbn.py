import sys
from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
)
from pytorch_lightning.loggers import (
    WandbLogger,
)
from pytorch_lightning.strategies import (
    DDPStrategy,
)

import argparse
import os
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(
    0,
    str(PROJECT_ROOT / "repos/SIT_FUSE/SIT_FUSE/src"),
)

from models.deep_cluster.pri_segf_iic_ps96 import (
    PrithviSegfIIC,
)

from datasets.tempo_patch_module_ps96_dbn import (
    TempoDataModule,
)



def dc_PrithviSegfIIC(
    yml_conf,
    dataset,
):

    use_wandb_logger = (
        yml_conf["logger"]["use_wandb"]
    )

    log_model = None
    project = None

    save_dir = yml_conf[
        "output"
    ]["out_dir"]

    if use_wandb_logger:

        log_model = yml_conf[
            "logger"
        ]["log_model"]

        save_dir = os.path.join(
            save_dir,
            yml_conf[
                "logger"
            ]["log_out_dir"],
        )

        project = yml_conf[
            "logger"
        ]["project"]

    save_dir = os.path.join(
        save_dir,
        "full_model",
    )

    accelerator = yml_conf[
        "cluster"
    ]["training"]["accelerator"]

    devices = yml_conf[
        "cluster"
    ]["training"]["devices"]

    precision = yml_conf[
        "cluster"
    ]["training"]["precision"]

    max_epochs = yml_conf[
        "cluster"
    ]["training"]["epochs"]

    gradient_clip_val = yml_conf[
        "cluster"
    ]["training"]["gradient_clip_val"]

    gauss_stdev = yml_conf[
        "cluster"
    ]["gauss_noise_stdev"]

    lambda_iid = yml_conf[
        "cluster"
    ]["lambda"]

    num_classes = yml_conf[
        "cluster"
    ]["num_classes"]

    feature_maps = yml_conf[
        "cluster"
    ]["feature_maps"]

    finetune_encoder = yml_conf[
        "cluster"
    ]["training"]["finetune_encoder"]

    lr = yml_conf[
        "cluster"
    ]["training"]["learning_rate"]

    weight_decay = yml_conf[
        "cluster"
    ]["training"]["weight_decay"]

    encoder_checkpoint = yml_conf[
        "model"
    ]["encoder_checkpoint"]

    embed_dim = yml_conf[
        "model"
    ]["embed_dim"]

    dense_channels = yml_conf[
        "model"
    ]["dense_channels"]

    model = PrithviSegfIIC(
        encoder_checkpoint=encoder_checkpoint,
        num_classes=num_classes,
        feature_maps=feature_maps,
        gauss_stdev=gauss_stdev,
        lambda_iid=lambda_iid,
        embed_dim=embed_dim,
        dense_channels=dense_channels,
        lr=lr,
        weight_decay=weight_decay,
        finetune_encoder=finetune_encoder,
    )

    # Prithvi encoder
    encoder = (
        model.pretrained_model
        .select_indices
        .encoder
    )

    for param in encoder.parameters():
        param.requires_grad = (
            finetune_encoder
        )

    # SegFormer decoder
    for param in (
        model.pretrained_model
        .decoder
        .parameters()
    ):
        param.requires_grad = True

    # IIC head
    for param in (
        model.mlp_head.parameters()
    ):
        param.requires_grad = True

    model.mlp_head.train()

    model.pretrained_model.decoder.train()

    if not finetune_encoder:
        encoder.eval()

    # Callbacks
    lr_monitor = LearningRateMonitor(
        logging_interval="step"
    )

    model_summary = ModelSummary(
        max_depth=2
    )

    checkpoint_steps = yml_conf[
        "cluster"
    ]["training"].get(
        "checkpoint_steps",
        100,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=save_dir,
        filename="pri_segf_iic",
        enable_version_counter=False,
        every_n_train_steps=checkpoint_steps,
        save_on_train_epoch_end=True,
        save_last=True,
    )

    os.makedirs(
        save_dir,
        exist_ok=True,
    )

    # Trainer
    strategy = "auto"

    if isinstance(devices, int):
        if devices > 1:
            strategy = DDPStrategy(
                find_unused_parameters=True
            )

    if use_wandb_logger:

        wandb_logger = WandbLogger(
            project=project,
            log_model=log_model,
            save_dir=save_dir,
        )

        trainer = pl.Trainer(
            default_root_dir=save_dir,
            accelerator=accelerator,
            devices=devices,
            strategy=strategy,
            precision=precision,
            max_epochs=max_epochs,
            callbacks=[
                lr_monitor,
                model_summary,
                checkpoint_callback,
            ],
            gradient_clip_val=gradient_clip_val,
            logger=wandb_logger,
        )

    else:

        trainer = pl.Trainer(
            default_root_dir=save_dir,
            accelerator=accelerator,
            devices=devices,
            strategy=strategy,
            precision=precision,
            max_epochs=max_epochs,
            callbacks=[
                lr_monitor,
                model_summary,
                checkpoint_callback,
            ],
            gradient_clip_val=gradient_clip_val,
        )

    # Resume after Slurm time limit
    last_checkpoint = os.path.join(
        save_dir,
        "last.ckpt",
    )

    ckpt_path = (
        last_checkpoint
        if os.path.exists(
            last_checkpoint
        )
        else None
    )

    trainer.fit(
        model,
        dataset,
        ckpt_path=ckpt_path,
    )

def read_yaml(yml_fpath):

    with open(
        yml_fpath,
        "r",
        encoding="utf-8",
    ) as file:

        return yaml.safe_load(
            file
        )

def run_tuning_outside(
    yml_fpath,
):

    yml_conf = read_yaml(
        yml_fpath
    )

    run_tuning(
        yml_conf
    )


def run_tuning(
    yml_conf,
):

    num_loader_workers = int(
        yml_conf[
            "data"
        ]["num_loader_workers"]
    )

    batch_size = yml_conf[
        "cluster"
    ]["training"]["batch_size"]

    dataset = TempoDataModule(
        yml_conf,
        batch_size,
        num_loader_workers,
    )

    dc_PrithviSegfIIC(
        yml_conf,
        dataset,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-y",
        "--yaml",
        help=(
            "YAML file for Prithvi, "
            "SegFormer, IIC, and output config."
        ),
        required=True,
    )

    args = parser.parse_args()

    run_tuning_outside(
        args.yaml
    )
