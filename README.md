# MRCG-LSTM reproducible R script

This repository contains the R script used to reproduce the empirical workflow of the MRCG-LSTM paper.

## Recommended R version

Use the latest available release from the official R Project website: **R 4.5.3**.

## Install all required packages

Open a fresh R session and run the block below exactly as written.

```r
# Core CRAN packages used by the script
install.packages(c(
  "quantmod",
  "xts",
  "zoo",
  "dplyr",
  "tibble",
  "tidyr",
  "waveslim",
  "Matrix",
  "torch",
  "randomForest",
  "forecast",
  "knitr",
  "coro",
  "keras3"
))

# Backend required by the proposed MRCG-LSTM model
# Restart R if requested after installation.
torch::install_torch()

# Backend required by the optional Keras baselines (MLP, LSTM, GRU)
keras3::install_keras(backend = "tensorflow")
```

## Run the script

Place the script in your working directory and run:

```r
source("RScriptGITHUB_with_algorithm_comments_and_ljungbox.R")
```

## What the script does

The script:
- downloads adjusted prices from Yahoo Finance,
- builds the return panel,
- selects and refits the proposed MRCG-LSTM model,
- runs the Random Forest and other benchmark models,
- aligns out-of-sample predictions across models,
- computes the reported metrics, Diebold--Mariano tests, and Ljung--Box residual diagnostics,
- saves the main outputs to the `results_reproducible` folder.

## Configuration notes

The script contains a `cfg` list near the top. The options below are useful if you want to simplify or shorten a run.

### 1) Keras baselines

By default, the script runs the Keras baselines (`MLP`, `LSTM`, and `GRU`):

```r
cfg$run_keras_baselines <- TRUE
```

Set it to `FALSE` if you want to skip those three models and run only the proposed model plus the non-Keras benchmarks:

```r
cfg$run_keras_baselines <- FALSE
```

### 2) Fixed MRCG-LSTM hyperparameters

This option controls whether the script performs the validation grid search over `(J, k)` for the proposed model.

- `cfg$use_fixed_mrcg_jk <- FALSE`  
  The script **does perform** the validation search over `grid_J` and `grid_k`, selects the best `(J, k)`, and then refits the final model.

- `cfg$use_fixed_mrcg_jk <- TRUE`  
  The script **skips** the `(J, k)` search and directly uses the values stored in:

```r
cfg$fixed_J
cfg$fixed_k
```

Example:

```r
cfg$use_fixed_mrcg_jk <- TRUE
cfg$fixed_J <- 3L
cfg$fixed_k <- 12L
```

### 3) Fixed Random Forest `mtry`

This option controls whether the script tunes the Random Forest `mtry` value on the validation block.

- `cfg$use_fixed_rf_mtry <- FALSE`  
  The script **does perform** validation-based tuning over `rf_mtry_grid` and selects the best `mtry`.

- `cfg$use_fixed_rf_mtry <- TRUE`  
  The script **skips** the `mtry` tuning step and directly uses:

```r
cfg$fixed_rf_mtry
```

Example:

```r
cfg$use_fixed_rf_mtry <- TRUE
cfg$fixed_rf_mtry <- 120L
```

## Output

All exported tables, figures, and intermediate results are written to:

```r
cfg$out_dir
```

By default, this folder is:

```r
"results_reproducible"
```
