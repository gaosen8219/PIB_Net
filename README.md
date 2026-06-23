# PIB-Net: A Physically Constrained Spatiotemporal Framework for mmWave Radar-Based Exercise Assessment

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch 2.0](https://img.shields.io/badge/pytorch-2.0.1-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the official modular PyTorch implementation of the paper **"PIB-Net: A Physically Constrained Spatiotemporal Framework for mmWave Radar-Based Exercise Assessment"**.

PIB-Net addresses the inherent challenges of millimeter-wave (mmWave) radar data, such as extreme sparsity and unstable specular reflections. It elegantly embeds **differentiable biomechanical constraints** (anatomical range-of-motion, temporal kinematic consistency, and bilateral sagittal symmetry) into the gradient optimization loop during training. Combined with a **Doppler-guided Graph Attention Network (DEST-GAT)**, the framework achieves high-precision, uncertainty-aware pose estimation and quantitative exercise quality evaluation for home-based fitness and rehabilitation.

---

## 🌟 Core Features

* **Point-to-Node Topological Mapping**: Leverages a learnable soft-assignment attention mechanism to automatically aggregate disordered, sparse radar point clouds into $K=17$ structured skeletal joints.
* **Doppler-Guided Graph Neural Network (DEST-GAT)**: Integrates rigid-body kinematic priors by utilizing the Doppler radial velocity divergence between adjacent joints to dynamically modulate skeletal edge weights, effectively suppressing spatial feature blurring.
* **Differentiable Biomechanical Loss Engine (PIB-Loss)**: Enforces physical laws, including joint Range-of-Motion (ROM) boundaries, kinematic chain temporal co-variance, and bilateral spatial symmetry during training. **Zero additional computational overhead during inference**.
* **Uncertainty-Aware EQA (UA-EQA)**: Computes epistemic uncertainty via Monte Carlo Dropout to automatically filter out low-confidence or out-of-distribution (OOD) corrupted inputs, guaranteeing patient safety in unsupervised home rehabilitation scenarios.

---

## 📁 Project Directory Structure

```text
pib_net_project/
│
├── environment.yml         # Conda environment configuration file
├── requirements.txt        # Pip dependencies list
├── data_utils.py           # Module 1: FMCW radar raw ADC signal frontend & fixed cardinality sampling
├── dataset.py              # Module 2: Actual data loading & spatiotemporal sliding window alignment
├── models.py               # Module 3: PointNet embedding + DEST-GAT + Multi-scale dilated causal temporal backbone
├── pib_loss.py             # Module 4: Differentiable biomechanical regularized loss engine (ROM + Chain + Sym)
├── init_and_run.py         # Module 5: Automated weight initialization & closed-loop pipeline test script
└── README.md               # This documentation file
