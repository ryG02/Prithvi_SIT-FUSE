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

<img width="1505" height="1029" alt="overall workflow" src="https://github.com/user-attachments/assets/1979bb8b-207b-4d83-ad7e-13bb8bb762d9" />

The experiment workflow starts with TEMPO L1B spectral data. Spectral quality control is first applied to remove invalid or low-quality bands. Six target TEMPO bands are then selected and converted into feature maps for model input.

The feature maps are divided into patches with different patch sizes, mainly patch size 48 and patch size 96. These patches are passed into the Prithvi encoder to extract spectral-spatial representations. A lightweight SegFormer-style decoder is used to reconstruct spatial feature maps from the encoder output.

The IIC clustering head is trained in an unsupervised way to produce cluster assignments. The model outputs context-free cluster maps first, and then hierarchical clustering is applied to further divide coarse parent clusters into more detailed sub-clusters.

After cluster maps are generated, GeoTIFF files are created so that the clustering results can be compared with geospatial reference data. HMS smoke and fire masks are used as external reference labels for context assignment. Selected cluster IDs are converted into binary smoke or fire prediction maps.

Finally, the prediction maps are matched with HMS truth masks and evaluated using the SIT-FUSE regrid-and-compare workflow. The evaluation reports metrics such as Precision, Recall, F1 score, SSIM, Dice, and baseline comparisons.

## Data

The data used in this project TEMPO/RAD_L1_V03/ are not included in the repository.

## Output

The main outputs of this repository include TEMPO 6-band feature maps, trained model checkpoints, context-free cluster maps, hierarchical cluster maps, georeferenced cluster GeoTIFFs, smoke/fire binary prediction maps, matchup YAML files, and evaluation logs.
