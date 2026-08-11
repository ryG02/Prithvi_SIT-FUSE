# Prithvi SIT-FUSE

This repository contains code for integrating Prithvi EO foundation model features into a SIT-FUSE-style unsupervised clustering workflow for TEMPO smoke and fire analysis.

The main goal of this project is to use TEMPO spectral observations, Prithvi encoder representations, a lightweight SegFormer-style decoder, and IIC clustering heads to generate context-free and hierarchical cluster maps. These cluster maps are then assigned to smoke or fire contexts using HMS reference masks and evaluated with the original SIT-FUSE regrid-and-compare workflow.

## Repository Structure

configs

This folder contains YAML configuration files used for training, GeoTIFF generation, context assignment, HMS matchup creation, and evaluation. The context assignment configs define how cluster IDs are compared with HMS smoke or fire masks and how selected clusters are converted into binary prediction maps.

decoder

This folder contains the SegFormer-like decoder module. The decoder is used to convert Prithvi encoder outputs back into spatial feature maps before applying the IIC clustering head.

models

This folder contains the model definitions used in the project. The deep_cluster folder includes the Prithvi + SegFormer + IIC model structures for patch size 48, patch size 96, and hierarchical IIC clustering.

scripts

This folder contains the main processing and experiment scripts. These scripts are used for TEMPO spectral quality control, TEMPO 6-band feature generation, patch creation, model training, cluster map generation, hierarchical output generation, GeoTIFF conversion, HMS smoke/fire data processing, context assignment, matchup creation, and evaluation.

## Main pipeline

<img width="1505" height="1029" alt="Pri_SF pipeline" src="https://github.com/user-attachments/assets/1979bb8b-207b-4d83-ad7e-13bb8bb762d9" />

The experiment workflow starts with TEMPO L1B spectral data. Spectral quality control is first applied to remove invalid or low-quality bands. Six target TEMPO bands are then selected and converted into feature maps for model input.

The feature maps are divided into patches with different patch sizes, mainly patch size 48 and patch size 96. These patches are passed into the Prithvi encoder to extract spectral-spatial representations. A lightweight SegFormer-style decoder is used to reconstruct spatial feature maps from the encoder output.

The IIC clustering head is trained in an unsupervised way to produce cluster assignments. The model outputs context-free cluster maps first, and then hierarchical clustering is applied to further divide coarse parent clusters into more detailed sub-clusters.

After cluster maps are generated, GeoTIFF files are created so that the clustering results can be compared with geospatial reference data. HMS smoke and fire masks are used as external reference labels for context assignment. Selected cluster IDs are converted into binary smoke or fire prediction maps.

Finally, the prediction maps are matched with HMS truth masks and evaluated using the SIT-FUSE regrid-and-compare workflow. The evaluation reports metrics such as Precision, Recall, F1 score, SSIM, Dice, and baseline comparisons.

## Important Scripts

spectral_qc.py

Performs spectral quality control for TEMPO bands.

match_tempo6_qc.py

Matches the selected TEMPO wavelengths to available valid bands after quality control.

batch_make_tempo6_feature_maps.py

Generates TEMPO 6-band feature maps for model input.

create_patches.py

Creates patch-based input samples from the TEMPO feature maps.

train_prisegf_iic_ps48.py

Trains the Prithvi + SegFormer + IIC model for patch size 48.

train_prisegf_iic_ps96.py

Trains the Prithvi + SegFormer + IIC model for patch size 96.

train_pri_segf_heir_iic.py

Trains or supports the hierarchical IIC clustering workflow.

generate_outputs.py

Generates context-free cluster outputs from the trained model.

generate_heir_outputs.py

Generates hierarchical cluster outputs.

generate_cluster_geotiffs.py

Converts cluster maps into georeferenced GeoTIFF files and creates context-assigned binary prediction maps.

class_compare.py

Compares cluster IDs with HMS smoke or fire masks and selects context-related clusters.

zonal_histogram.py

Computes zonal statistics between cluster maps and reference masks.

create_matchups.py

Creates matchup YAML files between SIT-FUSE prediction maps and HMS truth masks.

regrid_and_compare.py

Runs the original SIT-FUSE-style evaluation after regridding prediction and truth maps.

pull_hms_smoke_fire.py

Downloads or prepares HMS smoke and fire data for comparison.

## Data

The data used in this project TEMPO/RAD_L1_V03/ are not included in the repository.

## Output

The main outputs of this repository include TEMPO 6-band feature maps, trained model checkpoints, context-free cluster maps, hierarchical cluster maps, georeferenced cluster GeoTIFFs, smoke/fire binary prediction maps, matchup YAML files, and evaluation logs.

## Notes

This repository is intended for research experiments. Some scripts are used for testing or visualization, while the main workflow focuses on preprocessing, model training, cluster generation, context assignment, and evaluation.

The current method is based on unsupervised clustering and post-hoc context assignment. It does not directly train a supervised smoke or fire segmentation model. Therefore, the prediction quality depends strongly on the purity of the learned clusters and their spatial overlap with HMS reference masks.
