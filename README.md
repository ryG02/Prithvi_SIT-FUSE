# Prithvi SIT-FUSE

This repository contains code for integrating Prithvi EO foundation model features into a Segmentation, Instance Tracking, and data Fusion Using multi-SEnsor imagery (SIT-FUSE) framework for Segmentation, Instance Tracking, and data Fusion Using multi-SEnsor imagery (TEMPO) smoke analysis.

The main goal of this project is to use TEMPO spectral observations, Prithvi encoder representations, a lightweight SegFormer-style decoder, and IIC clustering heads to generate context-free and hierarchical cluster maps. These cluster maps are then assigned to smoke contexts using TEMPO-Advanced Baseline Imager Aerosol (TEMPO-ABI) Hybrid Aerosol Detection Product (ADP) reference masks and evaluated with the original SIT-FUSE regrid-and-compare workflow.

## Overall workflow

<img width="1505" height="1029" alt="overall workflow" src="https://github.com/user-attachments/assets/1979bb8b-207b-4d83-ad7e-13bb8bb762d9" />

Consisting of three stages: data preprocessing, fine-tuning, and evaluation.

TEMPO L1B radiances are reduced to six bands, processed through the frozen Prithvi encoder, All-MLP decoder, and IIC clustering head, and then context-assigned and evaluated against the ADP smoke reference.

## Fixed fine-tuning framework for Prithvi integration

<img width="1504" height="974" alt="Architecture" src="https://github.com/user-attachments/assets/ef9ca5d2-eb22-4a06-b12d-918fbfb91d1f" />

Selected intermediate and final Prithvi encoder outputs are projected and fused by the lightweight All-MLP decoder to generate dense patch-level features for IIC clustering and full-scene context-free cluster reconstruction.

## Data

The data used in this project TEMPO/RAD_L1_V03/ are not included in the repository.

## Experiments settings

| Hyperparameter | Value |
|---|---|
| Scene | 317 |
| Train/Test Split | 97/220 |
| Patch size | 48 × 48, 96 × 96 |
| Learning rate | 0.0001 |
| Parent cluster numbers | k = 50, k = 800 |
| First layer Epochs | 30 |
| Child cluster numbers | k = 20, k = 100 |
| Second layer Epochs | 10 |
| Finetune encoder | false |

## Output

The main outputs of this repository include TEMPO 6-band feature maps, trained model checkpoints, context-free cluster maps, hierarchical cluster maps, georeferenced cluster GeoTIFFs, smoke/fire binary prediction maps, matchup YAML files, and evaluation logs.
