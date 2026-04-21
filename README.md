# Neural Network Simulation for Device-Aware Learning

This repository contains five TensorFlow-based scripts for comparing a conventional digital optimizer with a custom device-aware optimizer that simulates asymmetric update behavior and stochastic noise during neural network training.

The code is organized as a small experimental suite across multiple datasets, including MNIST-style image classification, Fashion-MNIST, Iris, a small tabular dataset setting, and UCI HAR. The main purpose is to study how device-inspired update noise affects training dynamics, final accuracy, confusion patterns, and learned weight matrices.

## Overview

The core idea shared across the scripts is to replace standard gradient updates with a custom optimizer, `DeviceNoisySGD`, which:

- uses different effective learning rates for positive and negative updates;
- injects update noise controlled by target `R^2` parameters;
- enables comparison against a standard digital baseline optimizer.

Across the repository, each script trains one or more neural networks and saves visual or tabular outputs such as:

- validation accuracy curves;
- confusion matrices;
- learned weight heatmaps;
- weight tables in CSV format.

## Repository Contents

- `generated_tensorflow.py`: MNIST classification experiment comparing device-aware and digital training under both clean and noisy inputs.
- `Fashion_MNIST.py`: Fashion-MNIST classification experiment with a single-hidden-layer multilayer perceptron.
- `Iris_new.py`: Iris classification experiment on a small tabular dataset using a compact MLP.
- `Small_Dataset.py`: Small-dataset benchmark. The script first tries to read `small_dataset.csv`; otherwise it falls back to the Wine dataset from scikit-learn, and if that fails, generates a synthetic dataset.
- `UCI_HAR.py`: Human Activity Recognition experiment. The script first tries to load the HAR dataset from OpenML, then from a local copy, and finally falls back to a synthetic HAR-like dataset if neither is available.

## Method Summary

All scripts follow the same general workflow:

1. load a dataset;
2. preprocess the inputs by normalization or standardization;
3. optionally inject Gaussian noise into the input data;
4. train a model using the custom device-aware optimizer;
5. train a comparable digital baseline model;
6. evaluate the trained models;
7. save plots and weight visualizations for later analysis.

The custom optimizer is implemented in each script as `DeviceNoisySGD`, derived from `tf.keras.optimizers.SGD`. The implementation applies:

- `learning_rate` for one update direction;
- `learning_rate_negative` for the opposite update direction;
- `target_r_squared_pos` and `target_r_squared_neg` to control the amount of multiplicative update noise.

This design is intended to mimic non-ideal update behavior in physical or analog-inspired learning systems.

## Datasets

### 1. MNIST-style digit classification

`generated_tensorflow.py` expects a local file named `mnist.npz` in the repository root. It trains on:

- clean MNIST inputs;
- noisy MNIST inputs.

It compares:

- device-aware training on clean data;
- digital training on clean data;
- device-aware training on noisy data;
- digital training on noisy data.

### 2. Fashion-MNIST

`Fashion_MNIST.py` uses `tf.keras.datasets.fashion_mnist` and automatically downloads the dataset through TensorFlow/Keras if needed.

### 3. Iris

`Iris_new.py` uses the Iris dataset from `sklearn.datasets.load_iris`.

### 4. Small Dataset / Wine fallback

`Small_Dataset.py` attempts to load `small_dataset.csv`. If that file is not present, it uses the Wine dataset from scikit-learn. If loading fails, it creates a synthetic dataset for demonstration.

### 5. UCI HAR

`UCI_HAR.py` first tries to load the HAR dataset from OpenML. If that is unavailable, it tries a local directory under `~/uci_har/`. If neither source is available, the script creates synthetic HAR-like data.

## Model Configurations

The model architectures differ slightly by dataset:

- `generated_tensorflow.py`: `Flatten -> Dense(300, relu) -> Dense(10, softmax)`
- `Fashion_MNIST.py`: `Flatten -> Dense(300, relu) -> Dense(10, softmax)`
- `Iris_new.py`: `Dense(16, relu) -> Dense(3, softmax)`
- `Small_Dataset.py`: `Dense(32, relu) -> Dense(16, relu) -> Dense(n_classes, softmax)`
- `UCI_HAR.py`: `Dense(128, relu) -> Dense(64, relu) -> Dense(32, relu) -> Dense(n_classes, softmax)`

The digital baseline optimizer is not completely identical across all scripts:

- `generated_tensorflow.py` uses `Adam` for the digital baseline;
- the other scripts use standard `SGD` for the digital baseline.

This should be kept in mind when interpreting cross-script results.

## Requirements

The code was written in Python and depends on the following libraries:

- `tensorflow`
- `numpy`
- `matplotlib`
- `pandas`
- `seaborn`
- `scikit-learn`

You can install the main dependencies with:

```bash
pip install tensorflow numpy matplotlib pandas seaborn scikit-learn
```

## Running the Experiments

Run each experiment independently from the repository root:

```bash
python generated_tensorflow.py
python Fashion_MNIST.py
python Iris_new.py
python Small_Dataset.py
python UCI_HAR.py
```

## Outputs

### `generated_tensorflow.py`

This script saves figures in the repository root, including:

- `confusion_matrix_device_clean.png`
- `confusion_matrix_device_noisy.png`
- `device_clean_layers_combined.png`
- `device_noisy_layers_combined.png`
- `digital_clean_layers_combined.png`
- `digital_noisy_layers_combined.png`

The script also contains commented-out code for saving combined accuracy curves and CSV summaries.

### `Fashion_MNIST.py`

Outputs are written to:

```text
outputs/fashion_mnist/
```

Saved files include:

- `training_accuracy.png`
- `accuracy_per_epoch.csv`
- `device_layer1_heatmap.png`, `device_layer2_heatmap.png`
- `digital_layer1_heatmap.png`, `digital_layer2_heatmap.png`
- `device_layer1_weights.csv`, `device_layer2_weights.csv`
- `digital_layer1_weights.csv`, `digital_layer2_weights.csv`
- `device_confusion_matrix.png`
- `digital_confusion_matrix.png`

### `Iris_new.py`

Outputs are written to:

```text
outputs/iris/
```

Saved files include:

- `training_accuracy.png`
- `accuracy_per_epoch.csv`
- device and digital weight heatmaps;
- device and digital weight CSV files;
- device and digital confusion matrices.

### `Small_Dataset.py`

Outputs are written to:

```text
outputs/small_dataset/
```

Saved files include:

- `training_accuracy.png`
- `accuracy_per_epoch.csv`
- device and digital weight heatmaps;
- device and digital weight CSV files;
- device and digital confusion matrices.

### `UCI_HAR.py`

Outputs are written to:

```text
outputs/uci_har/
```

Saved files include:

- `training_accuracy.png`
- `accuracy_per_epoch.csv`
- device and digital weight heatmaps;
- device and digital weight CSV files;
- device and digital confusion matrices.

## Notes on Reproducibility

Several scripts contain stochastic components:

- random train/test splitting;
- Gaussian noise added to inputs;
- optimizer noise injected through `DeviceNoisySGD`;
- default random initialization of neural network weights.

Because random seeds are not consistently fixed in the current code, repeated runs may produce slightly different accuracies and figures.

In addition, some scripts use fallback datasets when the intended dataset is unavailable. For strict reproduction of a paper result, users should document:

- the exact dataset source used;
- package versions;
- whether noisy or clean inputs were used;
- the selected optimizer settings and learning rates.

## Limitations

- The optimizer implementation is duplicated across scripts rather than centralized in a shared module.
- Dataset loading behavior differs across files.
- Output naming conventions are not fully unified.
- `generated_tensorflow.py` requires a local `mnist.npz` file, while the other scripts load data from TensorFlow, scikit-learn, OpenML, or fallback sources.

These differences do not prevent the experiments from running, but they should be noted if this repository is used as supplementary code for a paper submission.

## Citation

If you use this repository in academic work, please cite the associated paper or project report and describe the exact script and dataset configuration used in your experiments.
