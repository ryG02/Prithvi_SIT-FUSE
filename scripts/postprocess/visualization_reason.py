from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# Project path
ROOT = Path("/umbc/rs/cybertrn/reu2026/team1/research/Pri_SF")
sys.path.insert(0, str(ROOT / "scripts/postprocess"))

from regrid_and_compare import (
    read_raster,
    resample_to_target,
    to_binary_mask,
    confusion_from_masks,
    compute_ssim,
)

# Settings
EXP = "ps48_k50"
RADIUS = 500
CASE = "20250110T204529Z_S010G09"

CSV_PATH = ROOT / "outputs/postprocess/regrid_and_compare" / EXP / "comparison_per_scene.csv"
OUTPUT_DIR = ROOT / "outputs/postprocess/high_ssim_visualization" / EXP
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load evaluation table and select the target case
df = pd.read_csv(CSV_PATH)
match = df[df["sit_fuse_map"].astype(str).str.contains(CASE, regex=False)]

if len(match) == 0:
    raise ValueError(f"Case not found: {CASE}")

row = match.iloc[0]
sf_path = Path(row["sit_fuse_map"])
truth_path = Path(row["truth_map"])

# Read prediction and truth rasters
sf = read_raster(str(sf_path))
truth = read_raster(str(truth_path))

sf_arr = sf["arr"].astype(np.int32).copy()
truth_arr = truth["arr"].astype(np.int32).copy()

# Reproduce evaluation preprocessing
sf_arr[np.isnan(sf_arr)] = -999999
sf_arr[sf_arr < 0] = 0

truth_arr[np.isnan(truth_arr)] = -999999
truth_arr[truth_arr > 1] = 1
truth_arr[truth_arr < 0] = 0

# Regrid TEMPO-ABI truth to the SIT-FUSE prediction grid
truth_on_sf = resample_to_target(
    str(truth_path),
    truth_arr,
    str(sf_path),
    radius_of_influence=RADIUS,
    fill_value=-999999,
)

# Generate binary masks and valid evaluation region
sf_mask, sf_valid = to_binary_mask(sf_arr, threshold=0.0, nodata=sf["nodata"])
truth_mask, truth_valid = to_binary_mask(truth_on_sf, threshold=0.0, nodata=-999999)
valid_eval = sf_valid & truth_valid

# Calculate evaluation metrics
tp, tn, fp, fn = confusion_from_masks(truth_mask, sf_mask, valid_eval)
ssim_value = compute_ssim(truth_mask, sf_mask, valid_eval)

n_valid = int(valid_eval.sum())
truth_positive = int(np.sum(truth_mask & valid_eval))
background_ratio = (tn + fp) / n_valid if n_valid > 0 else np.nan
truth_smoke_ratio = truth_positive / n_valid if n_valid > 0 else np.nan

# Prepare truth, prediction, and valid-mask displays
truth_display = truth_mask.astype(float)
pred_display = sf_mask.astype(float)

truth_display[~valid_eval] = np.nan
pred_display[~valid_eval] = np.nan

valid_display = valid_eval.astype(float)

# Build TP/TN/FP/FN error map
error_map = np.zeros(truth_mask.shape, dtype=np.int16)

error_map[valid_eval & (~truth_mask) & (~sf_mask)] = 1   # TN
error_map[valid_eval & truth_mask & sf_mask] = 2         # TP
error_map[valid_eval & (~truth_mask) & sf_mask] = 3      # FP
error_map[valid_eval & truth_mask & (~sf_mask)] = 4      # FN

# Define color maps
bw_cmap = ListedColormap(["black", "white"])
bw_cmap.set_bad("lightgray")

err_cmap = ListedColormap([
    "lightgray",   # Invalid
    "black",       # TN
    "limegreen",   # TP
    "red",         # FP
    "dodgerblue",  # FN
])

# Create the four-panel diagnostic figure
fig, axes = plt.subplots(1, 4, figsize=(16, 5))

axes[0].imshow(
    truth_display,
    cmap=bw_cmap,
    vmin=0,
    vmax=1,
    interpolation="nearest",
)
axes[0].set_title("(a) TEMPO-ABI Truth")

axes[1].imshow(
    pred_display,
    cmap=bw_cmap,
    vmin=0,
    vmax=1,
    interpolation="nearest",
)
axes[1].set_title("(b) SIT-FUSE Prediction")

axes[2].imshow(
    valid_display,
    cmap="gray",
    vmin=0,
    vmax=1,
    interpolation="nearest",
)
axes[2].set_title("(c) Valid Evaluation Mask")

axes[3].imshow(
    error_map,
    cmap=err_cmap,
    vmin=0,
    vmax=4,
    interpolation="nearest",
)
axes[3].set_title("(d) Error Map")

# Remove axis ticks
for ax in axes:
    ax.set_xticks([])
    ax.set_yticks([])

# Add error-map legend
legend_items = [
    Patch(facecolor="black", label="TN"),
    Patch(facecolor="limegreen", label="TP"),
    Patch(facecolor="red", label="FP"),
    Patch(facecolor="dodgerblue", label="FN"),
    Patch(facecolor="lightgray", label="Invalid"),
]

axes[3].legend(
    handles=legend_items,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.25),
    ncol=3,
    frameon=False,
    fontsize=8,
)

# Add scene-level evaluation statistics
fig.suptitle(
    f"{CASE} | SSIM={ssim_value:.3f} | TP={tp}, TN={tn}, FP={fp}, FN={fn} | "
    f"Truth smoke={truth_smoke_ratio*100:.2f}% | "
    f"Background={background_ratio*100:.2f}%",
    fontsize=11,
)

plt.tight_layout(rect=[0, 0.05, 1, 0.90])

# Save figure
output_path = OUTPUT_DIR / f"{CASE}_high_ssim_diagnostic.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

# Print summary
print("Saved:", output_path)
print(f"SSIM = {ssim_value:.6f}")
print(f"TP={tp}, TN={tn}, FP={fp}, FN={fn}")
print(f"Truth smoke ratio = {truth_smoke_ratio:.6f}")
print(f"Background ratio = {background_ratio:.6f}")
print(f"Valid pixels = {n_valid}")
