#!/usr/bin/env python3

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUNS = {
    "ps48": PROJECT_ROOT / "outputs/pri_segf_iic_ps48_k50/full_model/lightning_logs/version_199560",
    "ps96": PROJECT_ROOT / "outputs/pri_segf_iic_ps96_k50/full_model/lightning_logs/version_200130",
}

TAGS = [
    "train_loss_epoch",
    "val_loss",
]

OUT_DIR = PROJECT_ROOT / "outputs/loss_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_scalar_from_event(log_dir, tag):
    event_files = sorted(log_dir.glob("events.out.tfevents*"))

    if not event_files:
        raise FileNotFoundError(f"No event files found in {log_dir}")

    rows = []

    for event_file in event_files:
        event_accumulator = EventAccumulator(
            str(event_file),
            size_guidance={"scalars": 0},
        )

        event_accumulator.Reload()

        scalar_tags = event_accumulator.Tags().get("scalars", [])

        if tag not in scalar_tags:
            continue

        values = event_accumulator.Scalars(tag)

        for item in values:
            rows.append({
                "step": item.step,
                "wall_time": item.wall_time,
                "value": item.value,
            })

    if not rows:
        raise KeyError(f"Tag {tag} not found in {log_dir}")

    # Sort by step and keep the latest value if duplicated.
    rows = sorted(
        rows,
        key=lambda item: (
            item["step"],
            item["wall_time"],
        ),
    )

    unique_rows = {}
    for item in rows:
        unique_rows[item["step"]] = item

    final_rows = list(unique_rows.values())

    # Use epoch index for plotting.
    for index, item in enumerate(final_rows, start=1):
        item["epoch_index"] = index

    return final_rows


def plot_single_run(run_name, log_dir):
    fig, ax = plt.subplots(figsize=(8, 5))

    for tag in TAGS:
        values = load_scalar_from_event(
            log_dir=log_dir,
            tag=tag,
        )

        epochs = [
            item["epoch_index"]
            for item in values
        ]

        losses = [
            item["value"]
            for item in values
        ]

        if tag == "train_loss_epoch":
            label = "Training IIC loss"
            linestyle = "-"
            marker = "o"
        elif tag == "val_loss":
            label = "Validation IIC loss"
            linestyle = "--"
            marker = "s"
        else:
            label = tag
            linestyle = "-"
            marker = "o"

        ax.plot(
            epochs,
            losses,
            linestyle=linestyle,
            marker=marker,
            linewidth=2,
            markersize=4,
            label=label,
        )

    patch_label = "48×48" if run_name == "ps48" else "96×96"

    ax.set_title(
        f"Training and Validation IIC Loss ({patch_label})",
        fontsize=14,
    )

    ax.set_xlabel("Epoch")
    ax.set_ylabel("IIC Loss")

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    out_png = OUT_DIR / f"{run_name}_train_val_loss.png"

    fig.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[OK] Saved: {out_png}")


def main():
    for run_name, log_dir in RUNS.items():
        print(f"[INFO] Plotting {run_name}: {log_dir}")
        plot_single_run(
            run_name=run_name,
            log_dir=log_dir,
        )


if __name__ == "__main__":
    main()
