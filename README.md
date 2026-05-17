# CAN-SAFE / KAFS-RF

**KAN-Assisted Feature Selection for Lightweight Intrusion Detection in the Internet of Vehicles**

This repository contains the partially released source code for our research on lightweight intrusion detection in the Internet of Vehicles (IoV). The project implements a KAN-assisted feature selection pipeline for CAN-bus intrusion detection, where a Kolmogorov-Arnold Network (KAN) is used only as an offline nonlinear feature-scoring module, and a lightweight Random Forest classifier is used for online deployment.

The core idea is to decouple feature scoring from runtime classification. KAN is trained on the training folds to learn nonlinear class-discriminative patterns, then gradient-based attribution is computed on a held-out validation fold to rank the original CAN features. Only the selected top-k original feature indices are used by the downstream classifier, so KAN inference is not required during deployment.

## Overview

Modern in-vehicle CAN-bus intrusion detection systems must balance detection performance with strict deployment constraints. Full-feature models may achieve strong accuracy, but using all processed CAN features at runtime increases feature acquisition, normalization, memory access, and forwarding overhead.

This project focuses on aggressive feature compression for lightweight IoV intrusion detection. Instead of relying on tree-based feature selectors such as Boruta or SHAP-based rankings, the proposed framework uses KAN-based nonlinear attribution to identify compact yet discriminative original CAN features.

In the paper, the full framework is referred to as **KAFS-RF**:

> **KAFS-RF: A KAN-Assisted Feature Selection Framework for Lightweight Intrusion Detection in the Internet of Vehicles**

The repository name may also use **CAN-SAFE**, which emphasizes the application domain and objective:

> **CAN-SAFE: Compact Attribution-based Nonlinear Scoring and Feature Evaluation with KANs for Lightweight IoV Intrusion Detection**

## Repository Status

This repository is a **partial code release**. The currently released components include:

- Data preprocessing for the CIC-IoV2024 binary CSV release.
- Six-class label generation.
- Stratified fold generation.
- KAN training for offline feature scoring.
- Gradient × input based original feature importance computation.
- Top-k original feature selection for downstream lightweight classifiers.

Some experiment scripts, trained models, full benchmark outputs, and auxiliary analysis files may be released later depending on the publication and artifact-release schedule.

## Method Summary

The released code implements the following main workflow.

First, the preprocessing module reads the CIC-IoV2024 binary CSV files, keeps only numeric CAN-related features whose names start with `ID` or `DATA_`, generates a six-class label, normalizes the feature values, and splits the dataset into stratified folds.

Second, the KAN training module trains a FastKAN classifier on the training folds. The KAN model is not intended to be deployed as the final intrusion detector. It is only used as an offline nonlinear scoring model.

Third, the trained KAN computes feature importance on a validation fold using a gradient × input attribution score:

```text
importance_j = mean(| d logit_true / d x_j * x_j |)
