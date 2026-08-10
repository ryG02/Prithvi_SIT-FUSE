#!/usr/bin/env python3

from pathlib import Path
from collections import defaultdict

import yaml

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUNS = {
    "ps48": {
        "log_root": PROJECT_ROOT / "outputs/pri_segf_iic_ps48_k50/full_model_heir/lightning_logs",
        "yaml": PROJECT_ROOT / "configs/pri_segf_heir_iic_ps48.yaml",
    },
    "ps96": {
        "log_root": PROJECT_ROOT / "outputs/pri_segf_iic_ps96_k50/full_model_heir/lightning_logs",
        "yaml": PROJECT_ROOT / "configs/pri_segf_heir_iic_ps96.yaml",
    },
}

OUT_DIR = PROJECT_ROOT / "outputs/loss_plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# Only epoch-level tags.
TRAIN_EPOCH_TAGS = [
    "train_child_loss_epoch",
]

VAL_EPOCH_TAGS = [
    "val_child_loss",
    "val_child_loss_epoch",
]


def read_expected_epochs(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        yml = yaml.safe_load(f)

    return int(
        yml["cluster"]["heir"]["training"]["epochs"]
    )


def version_sort_key(path):
    name = path.name

    if name.startswith("version_"):
        try:
            return int(name.replace("version_", ""))
        except ValueError:
            return 999999

    return 999999


def load_values_from_event_file(event_file, candidate_tags):
    event_accumulator = EventAccumulator(
        str(event_file),
        size_guidance={"scalars": 0},
    )

    event_accumulator.Reload()

    available_tags = event_accumulator.Tags().get("scalars", [])

    selected_tag = None

    for tag in candidate_tags:
        if tag in available_tags:
            selected_tag = tag
            break

    if selected_tag is None:
        return None, []

    values = []

    for item in event_accumulator.Scalars(selected_tag):
        values.append({
            "step": item.step,
            "wall_time": item.wall_time,
            "value": item.value,
            "tag": selected_tag,
            "event_file": str(event_file),
        })

    return selected_tag, values


def load_all_epoch_values(log_root, candidate_tags):
    if not log_root.exists():
        raise FileNotFoundError(f"Log root does not exist: {log_root}")

    version_dirs = sorted(
        [
            path
            for path in log_root.glob("version_*")
            if path.is_dir()
        ],
        key=version_sort_key,
    )

    if not version_dirs:
        raise FileNotFoundError(f"No version_* directories found in {log_root}")

    all_values = []
    used_tags = set()

    for version_dir in version_dirs:
        event_files = sorted(
            version_dir.glob("events.out.tfevents*")
        )

        for event_file in event_files:
            selected_tag, values = load_values_from_event_file(
                event_file=event_file,
                candidate_tags=candidate_tags,
            )

            if selected_tag is not None:
                used_tags.add(selected_tag)

            for item in values:
                item["version"] = version_dir.name

            all_values.extend(values)

    all_values = sorted(
        all_values,
        key=lambda item: (
            item["wall_time"],
            item["step"],
            item["version"],
        ),
    )

    return all_values, sorted(used_tags)


def aggregate_by_expected_local_epoch(values, expected_epochs):

    by_epoch = defaultdict(list)

    for index, item in enumerate(values):
        local_epoch = (index % expected_epochs) + 1
        by_epoch[local_epoch].append(item["value"])

    curve = []

    for epoch in range(1, expected_epochs + 1):
        epoch_values = by_epoch.get(epoch, [])

        if not epoch_values:
            continue

        curve.append({
            "epoch": epoch,
            "loss": sum(epoch_values) / len(epoch_values),
            "num_values": len(epoch_values),
        })

    return curve


def plot_single_run(run_name, run_conf):
    log_root = run_conf["log_root"]
    yaml_path = run_conf["yaml"]

    expected_epochs = read_expected_epochs(yaml_path)

    train_values, train_tags = load_all_epoch_values(
        log_root=log_root,
        candidate_tags=TRAIN_EPOCH_TAGS,
    )

    val_values, val_tags = load_all_epoch_values(
        log_root=log_root,
        candidate_tags=VAL_EPOCH_TAGS,
    )

    if not train_values and not val_values:
        raise RuntimeError(
            f"No epoch-level loss values found in {log_root}"
        )

    train_curve = aggregate_by_expected_local_epoch(
        values=train_values,
        expected_epochs=expected_epochs,
    )

    val_curve = aggregate_by_expected_local_epoch(
        values=val_values,
        expected_epochs=expected_epochs,
    )

    print(f"[INFO] {run_name}: expected epochs from YAML = {expected_epochs}")
    print(f"[INFO] {run_name}: train tags used = {train_tags}")
    print(f"[INFO] {run_name}: val tags used = {val_tags}")
    print(f"[INFO] {run_name}: raw train scalar count = {len(train_values)}")
    print(f"[INFO] {run_name}: raw val scalar count = {len(val_values)}")
    print(f"[INFO] {run_name}: plotted train points = {len(train_curve)}")
    print(f"[INFO] {run_name}: plotted val points = {len(val_curve)}")

    fig, ax = plt.subplots(figsize=(8, 5))

    if train_curve:
        ax.plot(
            [item["epoch"] for item in train_curve],
            [item["loss"] for item in train_curve],
            linestyle="-",
            marker="o",
            linewidth=2,
            markersize=4,
            label="Mean training child IID loss",
        )

    if val_curve:
        ax.plot(
            [item["epoch"] for item in val_curve],
            [item["loss"] for item in val_curve],
            linestyle="--",
            marker="s",
            linewidth=2,
            markersize=4,
            label="Mean validation child IID loss",
        )

    patch_label = "48×48" if run_name == "ps48" else "96×96"

    ax.set_title(
        f"Hierarchical Child-Head Epoch IID Loss ({patch_label})",
        fontsize=14,
    )

    ax.set_xlabel("Local epoch within child-head training")
    ax.set_ylabel("IID Loss")

    ax.set_xticks(
        list(range(1, expected_epochs + 1))
    )

    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    out_png = OUT_DIR / f"{run_name}_heir_child_train_val_epoch_loss.png"

    fig.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"[OK] Saved: {out_png}")

    if train_curve:
        last = train_curve[-1]
        print(
            f"[INFO] {run_name}: last train epoch "
            f"{last['epoch']} loss = {last['loss']:.6f}, "
            f"averaged values = {last['num_values']}"
        )

    if val_curve:
        last = val_curve[-1]
        print(
            f"[INFO] {run_name}: last val epoch "
            f"{last['epoch']} loss = {last['loss']:.6f}, "
            f"averaged values = {last['num_values']}"
        )


def main():
    for run_name, run_conf in RUNS.items():
        print("=" * 80)
        print(f"[INFO] Plotting hierarchical epoch loss for {run_name}")
        print(f"[INFO] Log root: {run_conf['log_root']}")
        print(f"[INFO] YAML: {run_conf['yaml']}")

        try:
            plot_single_run(
                run_name=run_name,
                run_conf=run_conf,
            )
        except Exception as error:
            print(f"[WARN] Could not plot {run_name}: {error}")


if __name__ == "__main__":
    main()
