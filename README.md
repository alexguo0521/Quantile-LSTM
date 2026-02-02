# Deep Learning for Value-at-Risk (VaR) Forecasting

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview
This project implements a **Quantile LSTM** architecture to forecast Value-at-Risk (VaR) for financial returns (S&P 500). The goal is to improve capital efficiency and risk management by capturing non-linear dependencies and volatility clustering in financial time series.

The model is rigorously benchmarked against industry standards (GARCH-FHS) and validated using statistical hypothesis testing (Kupiec POF and Christoffersen CC tests).

## 🚀 Key Features & Enhancements
*   **Quantile LSTM Architecture:** Directly minimizes Quantile Loss to output VaR thresholds at 1%, 5%, and 10% confidence levels without assuming residual distributions.
*   **Expanding Window Cross-Validation:** Utilizes a 3-fold expanding window strategy to prevent data leakage and simulate real-world production retraining.
*   **High-Frequency Volatility Features:** Integrates Realized Volatility (RV5) and Bipower Variation (BV) to enhance predictive accuracy.
*   **Statistical Validation:** Evaluates performance not just on "Hit Rate," but using **Kupiec’s Proportion of Failures** (Unconditional Coverage) and **Christoffersen’s Conditional Coverage** tests.
*   **Ablation Studies:** Systematically tests the contribution of volatility estimators by training separate models excluding RV5 and BV.

## 📊 Methodology

### Data
The model uses `spy_data.csv` containing:
*   **Log Returns (`log_ret`)**
*   **Realized Volatility (`rv5`)**
*   **Bipower Variation (`bv`)**

### Model Architecture
*   **Type:** Long Short-Term Memory (LSTM)
*   **Input Window:** 21 days (approx. 1 trading month)
*   **Hidden Dimension:** 256
*   **Loss Function:** Weighted Quantile Loss (Weights: [10, 2, 1] for 1%, 5%, 10% quantiles)

### Benchmark
A **GARCH(1,1)** model with Student's t-distribution residuals and **Filtered Historical Simulation (FHS)** was used as the econometric baseline.

## 📈 Results

The Quantile LSTM demonstrated superior adaptability to volatility clustering compared to the GARCH baseline.

| Model | Q-Level | Hit Rate | Kupiec Test | Christoffersen Test |
| :--- | :--- | :--- | :--- | :--- |
| **Quantile LSTM** | 1% | 1.10% | PASS | FAIL |
| (Proposed) | 5% | 4.41% | **PASS** | **PASS** |
| | 10% | 9.37% | **PASS** | **PASS** |
| **GARCH-FHS** | 1% | 1.29% | PASS | FAIL |
| (Benchmark) | 5% | 3.23% | FAIL | FAIL |
| | 10% | 7.76% | FAIL | FAIL |

*The LSTM model successfully passed Conditional Coverage tests at 5% and 10%, indicating reliable risk estimates without clustering of failures.*

## 📂 Project Structure

```text
├── checkpts/               # Saved model weights (state dicts)
├── config.py               # Configuration file (Hyperparameters, file paths)
├── train.ipynb             # Main training loop for Quantile LSTM
├── cross_validation.ipynb  # 3-Fold Expanding Window CV logic
├── GARCH_standard.ipynb    # Implementation of GARCH-FHS benchmark
├── test_bv.ipynb           # Ablation study: Model performance without Bipower Variation
├── test_rv5.ipynb          # Ablation study: Model performance without Realized Volatility
└── test_compare.ipynb      # Final evaluation and plotting