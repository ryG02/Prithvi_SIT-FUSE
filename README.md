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

## Overall workflow

<img width="1505" height="1029" alt="overall workflow" src="https://github.com/user-attachments/assets/1979bb8b-207b-4d83-ad7e-13bb8bb762d9" />

Consisting of three stages: data preprocessing, fine-tuning, and evaluation.

The first challenge is the mismatch between TEMPO data and Prithvi's input requirements. To address this, we select six target wavelengths covering the ultraviolet and visible regions to capture smoke-related scattering sensitivity while maintaining broad spectral coverage.

After spectral quality control, we match each target wavelength to the nearest valid TEMPO band. These bands are stacked into a six-channel feature map, followed by valid-pixel masking and channel-wise normalization.

The two images show the original and processed feature maps. In the processed image on the right, bright regions indicate high radiance or strong scattering, likely associated with clouds or highly reflective atmospheric features, while bluish-gray regions may represent smoke, haze, or other scattering patterns.

Next, we divide the feature map into patches of 48 by 48 and 96 by 96. Smaller patches reduce padding, provide more training samples, and help maintain valid-pixel coverage, while larger patches offer a larger token grid and broader spatial context.

These patches pass through the frozen Prithvi encoder and decoder to generate dense spatial features, followed by clustering to produce context-free cluster maps.
Finally, context assignment and postprocessing generate binary smoke predictions for evaluation against the reference product.

## Data

The data used in this project TEMPO/RAD_L1_V03/ are not included in the repository.

## Output

The main outputs of this repository include TEMPO 6-band feature maps, trained model checkpoints, context-free cluster maps, hierarchical cluster maps, georeferenced cluster GeoTIFFs, smoke/fire binary prediction maps, matchup YAML files, and evaluation logs.
