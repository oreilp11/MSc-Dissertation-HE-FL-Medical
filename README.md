# Homomorphic Encryption for Federated Learning of Medical Models

This repository contains the complete codebase for the MSc dissertation titled *"Homomorphic Encryption for Federated Learning of Medical Models on Constrained Devices"*.

The project investigates the feasibility of integrating the Cheon-Kim-Kim-Song (CKKS) Homomorphic Encryption scheme with a Federated Learning workflow to train a privacy-preserving medical Disease Prediction Model. It provides a suite of Python scripts to replicate the experiments, including centralized training, standard federated learning, and HE-enhanced federated learning, along with tools for performance and overhead analysis.

## Table of Contents

1. [Codebase Structure](#codebase-structure)
1. [Setup and Installation](#setup-and-installation)
1. [Dataset](#dataset)
1. [Usage and Workflow](#usage-and-workflow)
1. [Results](#results)

## Codebase Structure

The repository is organized into several key scripts:

| File | Description |
| ---- | ----------- |
| `util.py` | Contains core utilities: PyTorch Dataset and Module classes for the data and model, functions for data preprocessing, metric generation, and CKKS context creation. |
| `central_train.py` | Trains the model in a traditional, centralized manner on the entire dataset. Establishes the performance baseline. |
| `central_test.py` | Evaluates a saved model (from any training method) against the hold-out test set to produce final performance metrics. |
| `fl_train.py` | Implements a standard Federated Learning simulation using the Flower framework without encryption. |
| `hefl_train.py` | Implements the HE-enhanced Federated Learning simulation. It supports both server-side and client-side averaging workflows for encrypted model aggregation. |
| `he_overhead.py` | A script to measure and analyze the computational (encryption/decryption time) and communication (ciphertext size) overhead introduced by HE.|
| `get_table.py` | A utility script to parse the CSV metric files generated during testing and create a summary table of the results. |

## Setup and Installation

To run the experiments, you'll need to set up a Python environment.

### Clone the repository

```console
git clone https://github.com/oreilp11/MSc-Dissertation-HE-FL-Medical.git
cd MSc-Dissertation-HE-FL-Medical
```

### Create a Python virtual environment

```console
python -m venv .venv
.venv\Scripts\activate  # On Unix platforms, use `source .venv/bin/activate`
```

### Install the required dependencies

```console
pip install -r requirements.txt
```

## Dataset

The project uses the [Heart Disease Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/heart-disease-health-indicators-dataset) from the CDC's Behavioral Risk Factor Surveillance System (BRSS).

Before training, the dataset must be preprocessed to balance the classes and split into training, validation, and test sets. This is handled by the `util.py` script.

## Usage and Workflow

The experimental workflow is designed to be executed sequentially.

### Step 1: Preprocess the Data

First, run the `util.py` script to balance and split the raw dataset. This will create the necessary `_train.csv`, `_val.csv`, and `_test.csv` files in the `datasets/` directory by default. It also generates the initial model weights required for the federated runs.

```console
python util.py --dataset_path path/to/your/heart_disease.csv
```

### Step 2: Run the Training Simulations

You can now run the different training scenarios. Each script will by defaults save the trained model weights in the `model_weights/` directory and training metrics in the `metrics_train/` directory.

#### Centralized Training

```console
python central_train.py --num-runs 5 --num-epochs 30
```

#### Standard Federated Learning

```console
python fl_train.py --num-runs 5 --num-rounds 30
```

#### HE-Enhanced Federated Learning

This script takes several arguments to configure the CKKS parameters. For example, to run Experiment 8 from the dissertation (client-side averaging, N=8192, q=[25,25], scale=2^20):

```console
python hefl_train.py --prefix "hefl_08" --num-runs 5 --num-rounds 30 --polymod 8192 --coeff-mod-bits 25 --scale 20 --client-side-avg
```

### Step 3: Evaluate the Models

After training, use `central_test.py` to evaluate the saved models on the test set. The script will generate test metrics in the `metrics_test/` directory by default.

#### Evaluate the centralized model

```console
python central_test.py --weights-prefix central
```

#### Evaluate one of the HE-FL models (e.g., experiment 8 with 10 clients)

```console
python central_test.py --weights-prefix hefl_08_10
```

### Step 4: Analyze Overheads and Results

#### Analyze HE Overhead

Run `he_overhead.py` to print the computational and communication overheads for the different HE parameter configurations.

```console
python he_overhead.py
```

#### Generate Summary Table

Finally, run `get_table.py` to compile the test metrics into a single summary CSV file.

```console
python get_table.py --summary-table-path "final_results.csv"
```

## Results

The execution of this codebase will produce the following artifacts:

- **Trained Model Weights (.pth):** Final model weights after each run of training.

- **Training Metrics (.csv):** Multi-run performance metrics on the training and validation sets.

- **Test Metrics (.csv):** Final performance metrics on the hold-out test set.

- **Summary Table (.csv):** A final, aggregated view of the model predictive performance results.
