# ============================================================
# Reproducible script for the MRCG-LSTM paper
# ------------------------------------------------------------
# This script contains the following sections:
# Each numbered block below is annotated so that readers can see which
# what each block does (data preparation, model fitting, benchmarks,
# aligned evaluation, and statistical tests).
#   0) Package checks and loading
#   1) Experimental configuration
#   2) Helper functions for preprocessing, modeling, and evaluation
#   3) Data download and return-panel construction
#   4) Validation-based model selection for MRCG-LSTM
#   5) Final MRCG-LSTM refit on train + validation and held-out test prediction
#   6) Random Forest benchmark under the same blocked chronology
#   7) Additional benchmark models under the common target-date convention
#   8) Aligned out-of-sample evaluation metrics
#   9) Diebold--Mariano tests versus MRCG-LSTM
#  10) Ljung--Box residual diagnostics for MRCG-LSTM
#  11) Session information for reproducibility
#
# IMPORTANT REPRODUCIBILITY NOTE
# Exact bit-for-bit replication is not always expected because:
#   - neural-network training is stochastic,
#   - Random Forest uses randomness / bootstrap,
#   - package versions and hardware may differ,
#   - Yahoo Finance adjusted prices can occasionally be revised.
# However, the overall experimental protocol and comparative conclusions
# should remain stable if the same code and comparable software versions are used.
# ============================================================

# =========================
# 0) Package checks and loading
# =========================
# Purpose: load the software stack required by the script.
# No modeling is done here; this block only verifies that the required
# R packages are available before the empirical pipeline starts.
required_pkgs <- c(
  "quantmod", "xts", "zoo", "dplyr", "tibble", "tidyr", "waveslim",
  "Matrix", "torch", "randomForest", "forecast", "knitr", "coro"
)

missing_pkgs <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  stop(
    "Please install the following packages before running this script:\n  ",
    paste(missing_pkgs, collapse = ", "),
    "\n\nAlso make sure the torch backend is installed with torch::install_torch().",
    call. = FALSE
  )
}

suppressPackageStartupMessages({
  library(quantmod)
  library(xts)
  library(zoo)
  library(dplyr)
  library(tibble)
  library(tidyr)
  library(waveslim)
  library(Matrix)
  library(torch)
  library(randomForest)
  library(forecast)
  library(knitr)
  library(coro)
})

# =========================
# 1) Experimental configuration
# =========================
# Purpose: collect in one place the main experimental choices:
# asset universe, sample period, wavelet filter, window length, blocked split,
# MRCG-LSTM dimensions/training settings, tuning grids, and RF settings.

cfg <- list(
  assets = c("SPY", "QQQ", "IWM", "GLD", "TLT"),
  target_asset = "SPY",
  start_date = as.Date("2018-01-01"),
  end_date   = as.Date("2025-12-31"),
  wf = "la8",
  w  = 64L,
  seed = 123L,

  # MRCG-LSTM architecture / training
  d = 16L,
  h = 16L,
  lr = 1e-3,
  batch_size = 64L,
  max_epochs = 200L,
  patience = 15L,

  # Tuning grids used for validation-based model selection
  grid_J = c(3L, 4L, 5L, 6L),
  grid_k = c(4L, 8L, 12L),

  # Optional shortcut: use fixed values and skip the (J, k) grid search
  use_fixed_mrcg_jk = FALSE,
  fixed_J = 3L,
  fixed_k = 12L,

  # Random Forest settings
  rf_lags = 5L,
  rf_ntree = 500L,
  rf_mtry_grid = c(20L, 40L, 60L, 80L, 100L, 120L, 140L),

  # Optional shortcut: use a fixed value and skip RF mtry tuning
  use_fixed_rf_mtry = FALSE,
  fixed_rf_mtry = 120L,

  # Optional deep-learning baselines in keras3 / TensorFlow
  run_keras_baselines = TRUE,

  # Output folder
  out_dir = "results_reproducible"
)

set.seed(cfg$seed)
torch_manual_seed(cfg$seed)

if (!dir.exists(cfg$out_dir)) dir.create(cfg$out_dir, recursive = TRUE)

# =========================
# 2) Helper functions for preprocessing, modeling, and evaluation
# =========================
# Purpose: define reusable building blocks used later in the script.
# In particular, this section contains code for:
#   - data preprocessing and feature construction,
#   - MODWT/MRA-based multiresolution features,
#   - correlation kNN graph construction,
#   - sequence-window creation and leakage-aware scaling,
#   - the proposed MRCG-LSTM architecture, training loop, and prediction routine,
#   - aligned evaluation utilities used for the final comparison tables.

rmse_vec <- function(y, yhat) sqrt(mean((y - yhat)^2))
mae_vec  <- function(y, yhat) mean(abs(y - yhat))

get_adj_close <- function(symbol, from, to) {
  x <- suppressWarnings(
    quantmod::getSymbols(symbol, src = "yahoo", from = from, to = to, auto.assign = FALSE)
  )
  adj <- quantmod::Ad(x)
  colnames(adj) <- symbol
  adj
}

make_mra_features <- function(r, J, wf = "la8") {
  r <- as.numeric(r)
  r <- r[is.finite(r)]
  J <- as.integer(J)

  waveslim::mra(
    r,
    wf = wf,
    J = J,
    method = "modwt",
    boundary = "periodic"
  )
}

build_feature_dataframe <- function(df_ret, assets, target_asset, J, wf) {
  feat_cols <- list()

  for (a in assets) {
    r <- df_ret[[a]]
    mr <- make_mra_features(r, J = J, wf = wf)

    for (j in seq_len(J)) {
      feat_cols[[paste0(a, "_D", j)]] <- as.numeric(mr[[paste0("D", j)]])
    }
    feat_cols[[paste0(a, "_S", J)]] <- as.numeric(mr[[paste0("S", J)]])
  }

  df_feat <- tibble(date = df_ret$date) %>%
    bind_cols(as_tibble(feat_cols)) %>%
    mutate(
      target_date = dplyr::lead(date, 1),
      y = dplyr::lead(df_ret[[target_asset]], 1)
    ) %>%
    filter(!is.na(target_date), !is.na(y))

  df_feat
}

split_602020 <- function(df) {
  n <- nrow(df)
  i_train_end <- floor(0.60 * n)
  i_val_end   <- floor(0.80 * n)

  list(
    train = df[1:i_train_end, , drop = FALSE],
    val   = df[(i_train_end + 1):i_val_end, , drop = FALSE],
    test  = df[(i_val_end + 1):n, , drop = FALSE],
    idx = list(train_end = i_train_end, val_end = i_val_end, n = n)
  )
}

fit_scaler <- function(train_df, feature_names) {
  mu <- sapply(train_df[feature_names], mean)
  sdv <- sapply(train_df[feature_names], sd)
  sdv[sdv == 0] <- 1
  list(mu = mu, sdv = sdv)
}

apply_scaler <- function(df, scaler, feature_names) {
  out <- df
  out[feature_names] <- sweep(out[feature_names], 2, scaler$mu, "-")
  out[feature_names] <- sweep(out[feature_names], 2, scaler$sdv, "/")
  out
}

build_knn_graph <- function(df_scaled, feature_names, k) {
  Xtr <- as.matrix(df_scaled[feature_names])
  C <- cor(Xtr, use = "pairwise.complete.obs")

  P <- ncol(C)
  A_dir <- matrix(0, nrow = P, ncol = P)

  for (i in seq_len(P)) {
    idx <- setdiff(seq_len(P), i)
    ord <- idx[order(abs(C[i, idx]), decreasing = TRUE)]
    nn <- head(ord, k)
    A_dir[i, nn] <- 1
  }

  A <- 0.5 * (A_dir + t(A_dir))
  diag(A) <- 1

  deg <- rowSums(A)
  D_inv_sqrt <- diag(1 / sqrt(deg))
  A_hat <- D_inv_sqrt %*% A %*% D_inv_sqrt

  list(
    C = C,
    A = A,
    A_hat = A_hat,
    A_hat_sp = Matrix::Matrix(A_hat, sparse = TRUE)
  )
}

make_windows_with_dates <- function(df_scaled, feature_names, w) {
  needed_cols <- c("target_date", "y")
  missing_cols <- setdiff(needed_cols, names(df_scaled))
  if (length(missing_cols) > 0) {
    stop(
      "make_windows_with_dates() requires the following columns in df_scaled: ",
      paste(needed_cols, collapse = ", "),
      ". Missing: ",
      paste(missing_cols, collapse = ", "),
      call. = FALSE
    )
  }

  X <- as.matrix(df_scaled[feature_names])
  y <- as.numeric(df_scaled$y)
  dates <- as.Date(df_scaled$target_date)
  n <- nrow(X)

  if (n < w) {
    stop("Not enough rows for window length w = ", w, ".", call. = FALSE)
  }

  Tidx <- w:n
  n_samp <- length(Tidx)

  X_seq <- array(NA_real_, dim = c(n_samp, w, ncol(X)))
  y_seq <- numeric(n_samp)
  date_seq <- as.Date(rep(NA, n_samp))

  for (s in seq_along(Tidx)) {
    t <- Tidx[s]
    X_seq[s, , ] <- X[(t - w + 1):t, , drop = FALSE]
    y_seq[s] <- y[t]
    date_seq[s] <- dates[t]
  }

  list(X_seq = X_seq, y_seq = y_seq, date_seq = date_seq)
}

to_tensor_dataset <- function(win) {
  X_arr <- array(win$X_seq, dim = dim(win$X_seq))
  y_mat <- matrix(as.numeric(win$y_seq), ncol = 1)

  X <- torch_tensor(X_arr, dtype = torch_float())
  y <- torch_tensor(y_mat, dtype = torch_float())

  tensor_dataset(X, y)
}

# Proposed model definition:
# this neural module implements the MRCG-LSTM forward pass
# (graph filtering + linear/ReLU embedding + one-layer LSTM head).
mrcg_lstm_module <- nn_module(
  initialize = function(P, d, h, Ahat_t) {
    self$P <- P
    self$d <- d
    self$h <- h
    self$Ahat_t <- Ahat_t

    self$fc1 <- nn_linear(P, d)
    self$lstm <- nn_lstm(
      input_size = d,
      hidden_size = h,
      num_layers = 1,
      batch_first = TRUE
    )
    self$fc_out <- nn_linear(h, 1)
  },
  forward = function(X) {
    B <- X$size(1)
    W <- X$size(2)

    X2 <- X$view(c(B * W, self$P))
    Xg <- X2$matmul(self$Ahat_t)
    Z  <- nnf_relu(self$fc1(Xg))
    Z3 <- Z$view(c(B, W, self$d))

    out <- self$lstm(Z3)
    Hseq <- out[[1]]
    Hlast <- Hseq[, W, ]
    yhat <- self$fc_out(Hlast)
    yhat
  }
)

# Training utility for the proposed model during validation-based selection.
# It builds the training-only graph, creates rolling windows, trains MRCG-LSTM,
# applies early stopping on the validation block, and returns the best epoch.

fit_mrcg_model <- function(train_sc, val_sc, feature_names, k, cfg, verbose = TRUE) {
  graph_obj <- build_knn_graph(train_sc, feature_names, k = k)

  Ahat_t <- torch_tensor(
    t(graph_obj$A_hat),
    dtype = torch_float()
  )

  win_train <- make_windows_with_dates(train_sc, feature_names, cfg$w)
  win_val   <- make_windows_with_dates(val_sc,   feature_names, cfg$w)

  dl_train <- dataloader(
    to_tensor_dataset(win_train),
    batch_size = cfg$batch_size,
    shuffle = TRUE
  )
  dl_val <- dataloader(
    to_tensor_dataset(win_val),
    batch_size = cfg$batch_size,
    shuffle = FALSE
  )

  model <- mrcg_lstm_module(
    P = length(feature_names),
    d = cfg$d,
    h = cfg$h,
    Ahat_t = Ahat_t
  )

  optimizer <- optim_adam(model$parameters, lr = cfg$lr)
  loss_fn <- nn_mse_loss()

  best_val <- Inf
  best_epoch <- 0L
  best_state <- NULL
  no_improve <- 0L
  history <- tibble(epoch = integer(), train_mse = numeric(), val_mse = numeric())

  for (epoch in seq_len(cfg$max_epochs)) {
    model$train()
    train_losses <- c()

    coro::loop(for (b in dl_train) {
      optimizer$zero_grad()
      Xb <- b[[1]]
      yb <- b[[2]]
      yhat <- model(Xb)
      loss <- loss_fn(yhat, yb)
      loss$backward()
      optimizer$step()
      train_losses <- c(train_losses, loss$item())
    })

    model$eval()
    val_losses <- c()

    coro::loop(for (b in dl_val) {
      Xb <- b[[1]]
      yb <- b[[2]]
      yhat <- model(Xb)
      loss <- loss_fn(yhat, yb)
      val_losses <- c(val_losses, loss$item())
    })

    tr_mse <- mean(train_losses)
    va_mse <- mean(val_losses)

    history <- bind_rows(
      history,
      tibble(epoch = epoch, train_mse = tr_mse, val_mse = va_mse)
    )

    if (verbose) {
      cat(sprintf("Epoch %3d | train MSE %.6f | val MSE %.6f\n", epoch, tr_mse, va_mse))
    }

    if (va_mse + 1e-12 < best_val) {
      best_val <- va_mse
      best_epoch <- epoch
      best_state <- lapply(model$state_dict(), function(x) x$clone())
      no_improve <- 0L
    } else {
      no_improve <- no_improve + 1L
      if (no_improve >= cfg$patience) {
        if (verbose) cat("Early stopping triggered.\n")
        break
      }
    }
  }

  if (!is.null(best_state)) {
    model$load_state_dict(best_state)
  }

  list(
    model = model,
    graph = graph_obj,
    best_val = best_val,
    best_epoch = best_epoch,
    history = history
  )
}

# Batched one-step-ahead prediction routine for the trained MRCG-LSTM model.
# This function implements the inference procedure summarized as Algorithm 2 in the paper.
# Given a fitted model, a fixed graph already stored inside the model,
# and a standardized evaluation block, it builds rolling windows and
# generates one-step-ahead predictions aligned by target date.

predict_mrcg <- function(model, df_scaled, feature_names, w) {
  win <- make_windows_with_dates(df_scaled, feature_names, w)

  dl <- dataloader(
    to_tensor_dataset(win),
    batch_size = 256,
    shuffle = FALSE
  )

  model$eval()
  preds <- c()

  coro::loop(for (b in dl) {
    Xb <- b[[1]]
    yhat <- model(Xb)$to(device = "cpu")$squeeze()
    preds <- c(preds, as.numeric(yhat))
  })

  tibble(
    date = win$date_seq,
    y_true = as.numeric(win$y_seq),
    y_hat = preds
  )
}

create_lags <- function(df, vars, L = 5L) {
  df_out <- df
  for (l in seq_len(L)) {
    for (v in vars) {
      df_out[[paste0(v, "_lag", l)]] <- dplyr::lag(df_out[[v]], l)
    }
  }
  df_out
}

build_rf_lagged <- function(df_feat, L) {
  rf_feature_names <- setdiff(names(df_feat), c("date", "target_date", "y"))

  create_lags(df_feat, vars = rf_feature_names, L = L) %>%
    tidyr::drop_na()
}

fit_rf_with_val_selection <- function(rf_train, rf_val, rf_mtry_grid, ntree, seed = 123L) {
  rf_x_cols <- setdiff(names(rf_train), c("date", "target_date", "y"))

  grid_results <- lapply(rf_mtry_grid, function(mtry_val) {
    set.seed(seed)
    fit <- randomForest::randomForest(
      x = rf_train[, rf_x_cols, drop = FALSE],
      y = rf_train$y,
      ntree = ntree,
      mtry = mtry_val,
      importance = TRUE
    )

    pred_val <- predict(fit, newdata = rf_val[, rf_x_cols, drop = FALSE])
    val_rmse <- rmse_vec(rf_val$y, pred_val)

    tibble(
      mtry = as.integer(mtry_val),
      val_rmse = val_rmse
    )
  }) %>% bind_rows()

  best_mtry <- grid_results$mtry[which.min(grid_results$val_rmse)]

  list(
    best_mtry = best_mtry,
    grid_results = grid_results
  )
}

directional_accuracy_vec <- function(y, yhat) {
  mean(sign(y) == sign(yhat))
}

aligned_metrics_table <- function(pred_list_named) {
  stopifnot(length(pred_list_named) >= 2)

  aligned <- Reduce(function(x, y) full_join(x, y, by = "date"), pred_list_named)

  y_true_cols <- grep("^y_true_", names(aligned), value = TRUE)
  pred_cols   <- grep("^y_hat_", names(aligned), value = TRUE)

  if (length(y_true_cols) == 0L) {
    stop("No y_true_* columns were found for alignment.", call. = FALSE)
  }

  keep_rows <- complete.cases(aligned[, c(y_true_cols, pred_cols), drop = FALSE])
  aligned <- aligned[keep_rows, , drop = FALSE]

  ref_y <- aligned[[y_true_cols[1]]]
  for (nm in y_true_cols[-1]) {
    if (!isTRUE(all.equal(ref_y, aligned[[nm]], tolerance = 1e-8))) {
      stop("Mismatch in y_true after date alignment.", call. = FALSE)
    }
  }

  out <- lapply(pred_cols, function(pred_col) {
    model_name <- sub("^y_hat_", "", pred_col)
    err <- ref_y - aligned[[pred_col]]

    tibble(
      Model = model_name,
      RMSE = rmse_vec(ref_y, aligned[[pred_col]]),
      MAE  = mae_vec(ref_y, aligned[[pred_col]]),
      R2   = 1 - sum(err^2) / sum((ref_y - mean(ref_y))^2),
      Directional_Accuracy = directional_accuracy_vec(ref_y, aligned[[pred_col]]),
      N = length(ref_y)
    )
  }) %>% bind_rows()

  list(aligned = aligned, metrics = out)
}

# =========================
# 3) Data download and return-panel construction
# =========================
# Purpose: download prices, compute returns, and build the aligned return panel.
# This block downloads adjusted closes, aligns trading dates across assets,
# computes daily log returns, and creates the common return panel used by all models.

cat("Downloading adjusted prices from Yahoo Finance...\n")

prices_list <- lapply(
  cfg$assets,
  get_adj_close,
  from = cfg$start_date,
  to = cfg$end_date
)

prices_xts <- do.call(merge, c(prices_list, all = FALSE))
prices_xts <- na.omit(prices_xts)

rets_xts <- diff(log(prices_xts))
rets_xts <- na.omit(rets_xts)

df_ret <- tibble(
  date = as.Date(index(rets_xts)),
  as.data.frame(coredata(rets_xts))
)

cat("Return panel ready.\n")
cat("Rows:", nrow(df_ret), "\n")
cat("Date range:", as.character(min(df_ret$date)), "to", as.character(max(df_ret$date)), "\n\n")

saveRDS(df_ret, file.path(cfg$out_dir, "df_ret.rds"))

# =========================
# 4) Validation-based model selection for MRCG-LSTM
# =========================
# Purpose: run the model-selection stage for the proposed method.
# START of the validation-based selection and final evaluation procedure
# summarized as Algorithm 1 in the paper.
# For each candidate (J, k), this block builds MODWT/MRA features, scales using
# the training block only, constructs the training-only correlation graph, trains
# MRCG-LSTM with early stopping, and records the best validation MSE/epoch.

cat("Selecting (J, k) for the proposed MRCG-LSTM model...\n")

if (isTRUE(cfg$use_fixed_mrcg_jk)) {
  best_J <- as.integer(cfg$fixed_J)
  best_k <- as.integer(cfg$fixed_k)

  # Default values that can be reused to skip tuning in future runs:
  # best_J <- 3L
  # best_k <- 12L

  tuning_results_mrcg <- tibble(
    J = best_J,
    k = best_k,
    val_mse = NA_real_,
    best_epoch = NA_integer_
  )

  best_df_feat <- build_feature_dataframe(
    df_ret = df_ret,
    assets = cfg$assets,
    target_asset = cfg$target_asset,
    J = best_J,
    wf = cfg$wf
  )

  splits_best <- split_602020(best_df_feat)
  feature_names <- setdiff(names(best_df_feat), c("date", "target_date", "y"))
  scaler_best <- fit_scaler(splits_best$train, feature_names)
  train_sc_best <- apply_scaler(splits_best$train, scaler_best, feature_names)
  val_sc_best   <- apply_scaler(splits_best$val,   scaler_best, feature_names)

  fit_tune <- fit_mrcg_model(
    train_sc = train_sc_best,
    val_sc   = val_sc_best,
    feature_names = feature_names,
    k = best_k,
    cfg = cfg,
    verbose = TRUE
  )

  best_epoch <- fit_tune$best_epoch
  best_val_mse <- fit_tune$best_val

  tuning_results_mrcg$val_mse[1] <- best_val_mse
  tuning_results_mrcg$best_epoch[1] <- best_epoch
} else {
  tuning_grid <- expand.grid(J = cfg$grid_J, k = cfg$grid_k, KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)

  tuning_results_mrcg <- vector("list", nrow(tuning_grid))
  best_val_mse <- Inf
  best_J <- NA_integer_
  best_k <- NA_integer_
  best_epoch <- NA_integer_
  best_df_feat <- NULL

  for (i in seq_len(nrow(tuning_grid))) {
    J_try <- as.integer(tuning_grid$J[i])
    k_try <- as.integer(tuning_grid$k[i])

    cat(sprintf("\n[MRCG tuning] Trying J = %d, k = %d\n", J_try, k_try))

    df_feat_try <- build_feature_dataframe(
      df_ret = df_ret,
      assets = cfg$assets,
      target_asset = cfg$target_asset,
      J = J_try,
      wf = cfg$wf
    )

    splits_try <- split_602020(df_feat_try)
    feature_names_try <- setdiff(names(df_feat_try), c("date", "target_date", "y"))
    scaler_try <- fit_scaler(splits_try$train, feature_names_try)

    train_sc_try <- apply_scaler(splits_try$train, scaler_try, feature_names_try)
    val_sc_try   <- apply_scaler(splits_try$val,   scaler_try, feature_names_try)

    fit_try <- fit_mrcg_model(
      train_sc = train_sc_try,
      val_sc   = val_sc_try,
      feature_names = feature_names_try,
      k = k_try,
      cfg = cfg,
      verbose = FALSE
    )

    tuning_results_mrcg[[i]] <- tibble(
      J = J_try,
      k = k_try,
      val_mse = fit_try$best_val,
      best_epoch = fit_try$best_epoch
    )

    cat(sprintf(
      "[MRCG tuning] J = %d, k = %d | best val MSE = %.6f | best epoch = %d\n",
      J_try, k_try, fit_try$best_val, fit_try$best_epoch
    ))

    if (fit_try$best_val < best_val_mse) {
      best_val_mse <- fit_try$best_val
      best_J <- J_try
      best_k <- k_try
      best_epoch <- fit_try$best_epoch
      best_df_feat <- df_feat_try
    }
  }

  tuning_results_mrcg <- bind_rows(tuning_results_mrcg)
}

cat("\nSelected MRCG-LSTM configuration:\n")
cat("best_J =", best_J, "\n")
cat("best_k =", best_k, "\n")
cat("best_epoch =", best_epoch, "\n")
cat("best validation MSE =", best_val_mse, "\n\n")

# To skip the tuning next time, uncomment and reuse the values below:
# cfg$use_fixed_mrcg_jk <- TRUE
# cfg$fixed_J <- 3L
# cfg$fixed_k <- 12L

write.csv(tuning_results_mrcg, file.path(cfg$out_dir, "tuning_results_mrcg.csv"), row.names = FALSE)

# =========================
# 5) Final MRCG-LSTM refit on train + validation and held-out test prediction
# =========================
# Continuation of the procedure summarized as Algorithm 1 in the paper.
# This block rebuilds the selected feature set, refits scaling and the graph on
# train + validation, trains the final MRCG-LSTM for the selected epoch count,
# and then calls the Algorithm 2 prediction routine to generate held-out test forecasts.

cat("Refitting the proposed MRCG-LSTM model with the selected configuration...\n")

if (is.null(best_df_feat)) {
  best_df_feat <- build_feature_dataframe(
    df_ret = df_ret,
    assets = cfg$assets,
    target_asset = cfg$target_asset,
    J = best_J,
    wf = cfg$wf
  )
}

feature_names <- setdiff(names(best_df_feat), c("date", "target_date", "y"))
splits_best <- split_602020(best_df_feat)

fit_df <- bind_rows(splits_best$train, splits_best$val)
test_df <- splits_best$test

scaler_fit <- fit_scaler(fit_df, feature_names)
fit_sc  <- apply_scaler(fit_df,  scaler_fit, feature_names)
test_sc <- apply_scaler(test_df, scaler_fit, feature_names)

graph_fit <- build_knn_graph(fit_sc, feature_names, k = best_k)

Ahat_t_fit <- torch_tensor(
  t(graph_fit$A_hat),
  dtype = torch_float()
)

win_fit  <- make_windows_with_dates(fit_sc,  feature_names, cfg$w)
win_test <- make_windows_with_dates(test_sc, feature_names, cfg$w)

dl_fit <- dataloader(
  to_tensor_dataset(win_fit),
  batch_size = cfg$batch_size,
  shuffle = TRUE
)
dl_test <- dataloader(
  to_tensor_dataset(win_test),
  batch_size = 256,
  shuffle = FALSE
)

model_mrcg_final <- mrcg_lstm_module(
  P = length(feature_names),
  d = cfg$d,
  h = cfg$h,
  Ahat_t = Ahat_t_fit
)

optimizer_final <- optim_adam(model_mrcg_final$parameters, lr = cfg$lr)
loss_fn_final <- nn_mse_loss()

for (epoch in seq_len(best_epoch)) {
  model_mrcg_final$train()
  train_losses <- c()

  coro::loop(for (b in dl_fit) {
    optimizer_final$zero_grad()
    Xb <- b[[1]]
    yb <- b[[2]]
    yhat <- model_mrcg_final(Xb)
    loss <- loss_fn_final(yhat, yb)
    loss$backward()
    optimizer_final$step()
    train_losses <- c(train_losses, loss$item())
  })

  cat(sprintf("[Final MRCG] Epoch %3d / %3d | fit MSE %.6f\n", epoch, best_epoch, mean(train_losses)))
}

pred_mrcg_df <- predict_mrcg(model_mrcg_final, test_sc, feature_names, cfg$w) %>%
  rename(y_hat_mrcg = y_hat)

saveRDS(best_df_feat, file.path(cfg$out_dir, "best_df_feat.rds"))
saveRDS(graph_fit$A_hat_sp, file.path(cfg$out_dir, "A_hat_final_sparse.rds"))
write.csv(pred_mrcg_df, file.path(cfg$out_dir, "pred_mrcg.csv"), row.names = FALSE)

# =========================
# 6) Random Forest benchmark under the same blocked chronology
# =========================
# Purpose: run the Random Forest benchmark with lagged multiresolution features.
# This block creates lagged multiresolution predictors, tunes mtry on the
# validation block, refits RF on train + validation, and produces test forecasts
# under the same blocked chronology used for the proposed model.

cat("\nBuilding lagged Random Forest data...\n")

rf_lagged <- build_rf_lagged(best_df_feat, L = cfg$rf_lags)
rf_splits <- split_602020(rf_lagged)

rf_train <- rf_splits$train
rf_val   <- rf_splits$val
rf_test  <- rf_splits$test

if (isTRUE(cfg$use_fixed_rf_mtry)) {
  best_mtry <- as.integer(cfg$fixed_rf_mtry)

  # Paper default that can be reused to skip tuning in future runs:
  # best_mtry <- 120L

  tuning_results_rf <- tibble(
    mtry = best_mtry,
    val_rmse = NA_real_
  )
} else {
  cat("Selecting Random Forest mtry on the validation block...\n")
  rf_tuning <- fit_rf_with_val_selection(
    rf_train = rf_train,
    rf_val   = rf_val,
    rf_mtry_grid = cfg$rf_mtry_grid,
    ntree = cfg$rf_ntree,
    seed = cfg$seed
  )

  best_mtry <- rf_tuning$best_mtry
  tuning_results_rf <- rf_tuning$grid_results
}

cat("Selected Random Forest mtry =", best_mtry, "\n\n")

# To skip RF tuning next time, uncomment and reuse the value below:
# cfg$use_fixed_rf_mtry <- TRUE
# cfg$fixed_rf_mtry <- 120L

write.csv(tuning_results_rf, file.path(cfg$out_dir, "tuning_results_rf.csv"), row.names = FALSE)

cat("Refitting Random Forest on train + validation...\n")
rf_fit_df <- bind_rows(rf_train, rf_val)
rf_x_cols <- setdiff(names(rf_fit_df), c("date", "target_date", "y"))

set.seed(cfg$seed)
rf_fit <- randomForest(
  x = rf_fit_df[, rf_x_cols, drop = FALSE],
  y = rf_fit_df$y,
  ntree = cfg$rf_ntree,
  mtry = best_mtry,
  importance = TRUE
)

rf_test_pred <- predict(rf_fit, newdata = rf_test[, rf_x_cols, drop = FALSE])

pred_rf_df <- tibble(
  date = rf_test$target_date,
  y_true = rf_test$y,
  y_hat_rf = as.numeric(rf_test_pred)
)

saveRDS(rf_fit, file.path(cfg$out_dir, "rf_fit.rds"))
write.csv(pred_rf_df, file.path(cfg$out_dir, "pred_rf.csv"), row.names = FALSE)

# =========================
# 7) Additional benchmark models under the common target-date convention
# =========================
# Purpose: run the non-RF comparator models:
# Naive-last, ARIMA, and the optional deep-learning baselines MLP/LSTM/GRU.
# All predictions are generated using the same target-date convention so that
# they can later be aligned fairly with MRCG-LSTM.

cat("Computing additional baselines...\n")

# Build a raw-return dataframe using the same target-date convention:
#   - date        = information date t
#   - target_date = prediction date t+1
#   - y           = next-day SPY return r_{t+1}
base_raw_df <- df_ret %>%
  transmute(
    date = date,
    target_date = dplyr::lead(date, 1),
    across(all_of(cfg$assets)),
    y = dplyr::lead(.data[[cfg$target_asset]], 1)
  ) %>%
  filter(!is.na(target_date), !is.na(y))

base_splits <- split_602020(base_raw_df)
base_fit_df  <- bind_rows(base_splits$train, base_splits$val)
base_test_df <- base_splits$test

# ---- Naive benchmark ----
# Predict next-day SPY return using today's observed SPY return.
pred_naive_df <- base_test_df %>%
  transmute(
    date = target_date,
    y_true = y,
    y_hat_naive = .data[[cfg$target_asset]]
  )

# ---- ARIMA benchmark ----
# Fit on the full fit period and forecast over the held-out test block.
cat("Running ARIMA baseline...\n")
fit_arima <- forecast::auto.arima(base_fit_df$y)
pred_arima_vals <- as.numeric(
  forecast::forecast(fit_arima, h = nrow(base_test_df))$mean
)

pred_arima_df <- tibble(
  date = base_test_df$target_date,
  y_true = base_test_df$y,
  y_hat_arima = pred_arima_vals
)

# ---- Optional Keras baselines (MLP, LSTM, GRU) ----
pred_mlp_df  <- NULL
pred_lstm_df <- NULL
pred_gru_df  <- NULL

if (isTRUE(cfg$run_keras_baselines)) {
  cat("Keras baselines requested: MLP, LSTM, GRU.\n")
  keras_ready <- TRUE

  if (!requireNamespace("keras3", quietly = TRUE)) {
    message("keras3 not installed. Optional Keras baselines will be skipped.")
    keras_ready <- FALSE
  }

  if (keras_ready) {
    tryCatch({
      library(keras3)

      make_windows_raw_with_target_date <- function(df, w, x_cols, y_col = "y") {
        X <- as.matrix(df[x_cols])
        y <- as.numeric(df[[y_col]])
        dates <- as.Date(df$target_date)
        n <- nrow(df)

        if (n < w) stop("Not enough rows for Keras baseline windows.")

        idx <- w:n
        X_seq <- array(NA_real_, dim = c(length(idx), w, length(x_cols)))
        y_seq <- numeric(length(idx))
        d_seq <- as.Date(rep(NA, length(idx)))

        for (i in seq_along(idx)) {
          t <- idx[i]
          X_seq[i, , ] <- X[(t - w + 1):t, , drop = FALSE]
          y_seq[i] <- y[t]
          d_seq[i] <- dates[t]
        }

        list(X = X_seq, y = y_seq, dates = d_seq)
      }

      x_cols_baseline <- cfg$assets

      base_fit_scaler <- fit_scaler(base_fit_df, x_cols_baseline)
      base_fit_sc  <- apply_scaler(base_fit_df,  base_fit_scaler, x_cols_baseline)
      base_test_sc <- apply_scaler(base_test_df, base_fit_scaler, x_cols_baseline)

      win_fit_keras  <- make_windows_raw_with_target_date(base_fit_sc,  cfg$w, x_cols_baseline, y_col = "y")
      win_test_keras <- make_windows_raw_with_target_date(base_test_sc, cfg$w, x_cols_baseline, y_col = "y")

      # Create a pseudo-validation split from the end of the fit period for early stopping
      n_fit_samples <- dim(win_fit_keras$X)[1]
      n_val_keras <- max(20L, floor(0.20 * n_fit_samples))
      idx_train_keras <- seq_len(n_fit_samples - n_val_keras)
      idx_val_keras   <- (n_fit_samples - n_val_keras + 1L):n_fit_samples

      Xtr_seq <- win_fit_keras$X[idx_train_keras, , , drop = FALSE]
      ytr_seq <- win_fit_keras$y[idx_train_keras]
      Xva_seq <- win_fit_keras$X[idx_val_keras, , , drop = FALSE]
      yva_seq <- win_fit_keras$y[idx_val_keras]
      Xte_seq <- win_test_keras$X
      yte_seq <- win_test_keras$y
      dte_seq <- win_test_keras$dates

      flatten_3d <- function(X) {
        matrix(X, nrow = dim(X)[1], ncol = prod(dim(X)[2:3]))
      }

      Xtr_mlp <- flatten_3d(Xtr_seq)
      Xva_mlp <- flatten_3d(Xva_seq)
      Xte_mlp <- flatten_3d(Xte_seq)

      cb_es <- keras3::callback_early_stopping(
        monitor = "val_loss",
        patience = 10,
        restore_best_weights = TRUE
      )

      # MLP
      cat("Training MLP baseline...\n")
      mlp <- keras3::keras_model_sequential() |>
        keras3::layer_dense(units = 64, activation = "relu", input_shape = ncol(Xtr_mlp)) |>
        keras3::layer_dense(units = 32, activation = "relu") |>
        keras3::layer_dense(units = 1)

      mlp |>
        keras3::compile(
          optimizer = keras3::optimizer_adam(learning_rate = 1e-3),
          loss = "mse"
        )

      mlp |>
        keras3::fit(
          x = Xtr_mlp, y = ytr_seq,
          validation_data = list(Xva_mlp, yva_seq),
          epochs = 200,
          batch_size = 32,
          callbacks = list(cb_es),
          verbose = 0
        )

      yhat_mlp <- as.numeric(predict(mlp, Xte_mlp, verbose = 0))
      pred_mlp_df <- tibble(
        date = dte_seq,
        y_true = yte_seq,
        y_hat_mlp = yhat_mlp
      )
      cat("MLP baseline finished.\n")

      # LSTM
      cat("Training LSTM baseline...\n")
      lstm_mod <- keras3::keras_model_sequential() |>
        keras3::layer_lstm(units = 32, input_shape = c(cfg$w, length(x_cols_baseline))) |>
        keras3::layer_dense(units = 1)

      lstm_mod |>
        keras3::compile(
          optimizer = keras3::optimizer_adam(learning_rate = 1e-3),
          loss = "mse"
        )

      lstm_mod |>
        keras3::fit(
          x = Xtr_seq, y = ytr_seq,
          validation_data = list(Xva_seq, yva_seq),
          epochs = 200,
          batch_size = 32,
          callbacks = list(cb_es),
          verbose = 0
        )

      yhat_lstm <- as.numeric(predict(lstm_mod, Xte_seq, verbose = 0))
      pred_lstm_df <- tibble(
        date = dte_seq,
        y_true = yte_seq,
        y_hat_lstm = yhat_lstm
      )
      cat("LSTM baseline finished.\n")

      # GRU
      cat("Training GRU baseline...\n")
      gru_mod <- keras3::keras_model_sequential() |>
        keras3::layer_gru(units = 32, input_shape = c(cfg$w, length(x_cols_baseline))) |>
        keras3::layer_dense(units = 1)

      gru_mod |>
        keras3::compile(
          optimizer = keras3::optimizer_adam(learning_rate = 1e-3),
          loss = "mse"
        )

      gru_mod |>
        keras3::fit(
          x = Xtr_seq, y = ytr_seq,
          validation_data = list(Xva_seq, yva_seq),
          epochs = 200,
          batch_size = 32,
          callbacks = list(cb_es),
          verbose = 0
        )

      yhat_gru <- as.numeric(predict(gru_mod, Xte_seq, verbose = 0))
      pred_gru_df <- tibble(
        date = dte_seq,
        y_true = yte_seq,
        y_hat_gru = yhat_gru
      )
      cat("GRU baseline finished.\n")

    }, error = function(e) {
      message("Optional Keras baselines were skipped: ", e$message)
    })
  }
} else {
  cat("Keras baselines are disabled in cfg$run_keras_baselines.\n")
}

cat("\nBaseline prediction data frames created.\n")
cat("Naive rows:", nrow(pred_naive_df), "\n")
cat("ARIMA rows:", nrow(pred_arima_df), "\n")
if (!is.null(pred_mlp_df)) {
  cat("MLP rows:",  nrow(pred_mlp_df),  "\n")
} else {
  cat("MLP rows: not available\n")
}
if (!is.null(pred_lstm_df)) {
  cat("LSTM rows:", nrow(pred_lstm_df), "\n")
} else {
  cat("LSTM rows: not available\n")
}
if (!is.null(pred_gru_df)) {
  cat("GRU rows:",  nrow(pred_gru_df),  "\n")
} else {
  cat("GRU rows: not available\n")
}

cat("\nHead of pred_naive_df:\n")
print(head(pred_naive_df, 3))

cat("\nHead of pred_arima_df:\n")
print(head(pred_arima_df, 3))

if (!is.null(pred_mlp_df)) {
  cat("\nHead of pred_mlp_df:\n")
  print(head(pred_mlp_df, 3))
}
if (!is.null(pred_lstm_df)) {
  cat("\nHead of pred_lstm_df:\n")
  print(head(pred_lstm_df, 3))
}
if (!is.null(pred_gru_df)) {
  cat("\nHead of pred_gru_df:\n")
  print(head(pred_gru_df, 3))
}

baseline_metrics <- bind_rows(
  tibble(
    Model = "Naive",
    RMSE = rmse_vec(pred_naive_df$y_true, pred_naive_df$y_hat_naive),
    MAE  = mae_vec(pred_naive_df$y_true, pred_naive_df$y_hat_naive),
    N    = nrow(pred_naive_df)
  ),
  tibble(
    Model = "ARIMA",
    RMSE = rmse_vec(pred_arima_df$y_true, pred_arima_df$y_hat_arima),
    MAE  = mae_vec(pred_arima_df$y_true, pred_arima_df$y_hat_arima),
    N    = nrow(pred_arima_df)
  )
)

if (!is.null(pred_mlp_df)) {
  baseline_metrics <- bind_rows(
    baseline_metrics,
    tibble(
      Model = "MLP",
      RMSE = rmse_vec(pred_mlp_df$y_true, pred_mlp_df$y_hat_mlp),
      MAE  = mae_vec(pred_mlp_df$y_true, pred_mlp_df$y_hat_mlp),
      N    = nrow(pred_mlp_df)
    )
  )
}
if (!is.null(pred_lstm_df)) {
  baseline_metrics <- bind_rows(
    baseline_metrics,
    tibble(
      Model = "LSTM",
      RMSE = rmse_vec(pred_lstm_df$y_true, pred_lstm_df$y_hat_lstm),
      MAE  = mae_vec(pred_lstm_df$y_true, pred_lstm_df$y_hat_lstm),
      N    = nrow(pred_lstm_df)
    )
  )
}
if (!is.null(pred_gru_df)) {
  baseline_metrics <- bind_rows(
    baseline_metrics,
    tibble(
      Model = "GRU",
      RMSE = rmse_vec(pred_gru_df$y_true, pred_gru_df$y_hat_gru),
      MAE  = mae_vec(pred_gru_df$y_true, pred_gru_df$y_hat_gru),
      N    = nrow(pred_gru_df)
    )
  )
}

cat("\nBaseline metrics summary:\n")
print(baseline_metrics)

write.csv(pred_naive_df, file.path(cfg$out_dir, "pred_naive.csv"), row.names = FALSE)
write.csv(pred_arima_df, file.path(cfg$out_dir, "pred_arima.csv"), row.names = FALSE)
if (!is.null(pred_mlp_df))  write.csv(pred_mlp_df,  file.path(cfg$out_dir, "pred_mlp.csv"),  row.names = FALSE)
if (!is.null(pred_lstm_df)) write.csv(pred_lstm_df, file.path(cfg$out_dir, "pred_lstm.csv"), row.names = FALSE)
if (!is.null(pred_gru_df))  write.csv(pred_gru_df,  file.path(cfg$out_dir, "pred_gru.csv"),  row.names = FALSE)
write.csv(baseline_metrics, file.path(cfg$out_dir, "baseline_metrics_summary.csv"), row.names = FALSE)

cat("\nBaseline CSV files saved in:", cfg$out_dir, "\n\n")

# =========================
# 8) Aligned out-of-sample evaluation metrics
# =========================
# Purpose: build the common comparison table.
# This block continues the evaluation procedure summarized as Algorithm 1 in the paper.
# Because some models lose observations due to windowing, this block aligns
# all predictions by target date and computes the final shared RMSE/MAE/R2
# and directional-accuracy metrics on exactly the same realized test returns.
# Some models naturally lose a few observations because of rolling-window
# requirements. We therefore align predictions by TARGET DATE before computing
# the final comparison table.

cat("Aligning test dates across models...\n")

pred_list_for_alignment <- list(
  pred_mrcg_df  %>% select(date, y_true_mrcg = y_true, y_hat_mrcg),
  pred_rf_df    %>% select(date, y_true_rf = y_true, y_hat_rf),
  pred_naive_df %>% select(date, y_true_naive = y_true, y_hat_naive),
  pred_arima_df %>% select(date, y_true_arima = y_true, y_hat_arima)
)

if (!is.null(pred_mlp_df)) {
  pred_list_for_alignment[[length(pred_list_for_alignment) + 1L]] <- pred_mlp_df %>%
    select(date, y_true_mlp = y_true, y_hat_mlp)
}
if (!is.null(pred_lstm_df)) {
  pred_list_for_alignment[[length(pred_list_for_alignment) + 1L]] <- pred_lstm_df %>%
    select(date, y_true_lstm = y_true, y_hat_lstm)
}
if (!is.null(pred_gru_df)) {
  pred_list_for_alignment[[length(pred_list_for_alignment) + 1L]] <- pred_gru_df %>%
    select(date, y_true_gru = y_true, y_hat_gru)
}

aligned_bundle <- aligned_metrics_table(pred_list_for_alignment)
aligned_df <- aligned_bundle$aligned
results_table <- aligned_bundle$metrics %>%
  arrange(RMSE)

write.csv(aligned_df, file.path(cfg$out_dir, "aligned_predictions.csv"), row.names = FALSE)
write.csv(results_table, file.path(cfg$out_dir, "results_table.csv"), row.names = FALSE)

cat("\nFinal aligned metrics table:\n")
print(results_table)

latex_code <- knitr::kable(
  results_table %>%
    mutate(
      RMSE = sprintf("%.9f", RMSE),
      MAE  = sprintf("%.9f", MAE),
      R2   = sprintf("%.6f", R2),
      Directional_Accuracy = sprintf("%.6f", Directional_Accuracy)
    ),
  format = "latex",
  booktabs = TRUE,
  caption = "Aligned test-set metrics using the common target-date intersection.",
  label = "tab:aligned_test_metrics"
)

writeLines(latex_code, file.path(cfg$out_dir, "Table_Aligned_TestMetrics.tex"))


# ============================================
# 9) Diebold--Mariano tests versus MRCG-LSTM
# ============================================
# This block completes the comparative evaluation summarized in Algorithm 1.
# It aligns MRCG-LSTM with each competing model date by date and then
# runs the Diebold--Mariano tests used for the statistical comparison.

cat("Running Diebold-Mariano tests against MRCG-LSTM...\n")

run_dm_vs_mrcg <- function(pred_mrcg_df,
                           pred_other_df,
                           baseline_name,
                           pred_col,
                           force_aligned_n_in_label = FALSE,
                           tol = 1e-8) {

  other_small <- pred_other_df %>%
    dplyr::select(date, y_true, dplyr::all_of(pred_col))

  names(other_small) <- c("date", "y_true_other", "y_hat_other")

  aligned_pair <- dplyr::inner_join(
    pred_mrcg_df %>%
      dplyr::select(date, y_true_mrcg = y_true, y_hat_mrcg),
    other_small,
    by = "date"
  )

  if (nrow(aligned_pair) == 0) {
    stop("No common dates found for DM test with baseline: ", baseline_name, call. = FALSE)
  }

  max_diff <- max(abs(aligned_pair$y_true_mrcg - aligned_pair$y_true_other), na.rm = TRUE)
  if (is.finite(max_diff) && max_diff > tol) {
    stop(
      "Mismatch in y_true after pairwise alignment for baseline: ",
      baseline_name,
      ". Max abs diff = ",
      signif(max_diff, 6),
      call. = FALSE
    )
  }

  e_mrcg  <- aligned_pair$y_true_mrcg - aligned_pair$y_hat_mrcg
  e_other <- aligned_pair$y_true_mrcg - aligned_pair$y_hat_other

  dm_out <- forecast::dm.test(
    e1 = e_mrcg,
    e2 = e_other,
    h = 1,
    power = 2
  )

  label <- paste0("MRCG-LSTM vs ", baseline_name)

  if (force_aligned_n_in_label || nrow(aligned_pair) != nrow(pred_mrcg_df)) {
    label <- paste0(label, " (aligned N=", nrow(aligned_pair), ")")
  }

  tibble::tibble(
    Comparison = label,
    Statistic = unname(dm_out$statistic),
    p_value = dm_out$p.value,
    N = nrow(aligned_pair)
  )
}

dm_rows <- list()

# Order chosen for the summary table
dm_rows[[length(dm_rows) + 1L]] <- run_dm_vs_mrcg(
  pred_mrcg_df = pred_mrcg_df,
  pred_other_df = pred_arima_df,
  baseline_name = "ARIMA",
  pred_col = "y_hat_arima"
)

dm_rows[[length(dm_rows) + 1L]] <- run_dm_vs_mrcg(
  pred_mrcg_df = pred_mrcg_df,
  pred_other_df = pred_naive_df,
  baseline_name = "Naive",
  pred_col = "y_hat_naive"
)

if (!is.null(pred_mlp_df)) {
  dm_rows[[length(dm_rows) + 1L]] <- run_dm_vs_mrcg(
    pred_mrcg_df = pred_mrcg_df,
    pred_other_df = pred_mlp_df,
    baseline_name = "MLP",
    pred_col = "y_hat_mlp"
  )
}

if (!is.null(pred_lstm_df)) {
  dm_rows[[length(dm_rows) + 1L]] <- run_dm_vs_mrcg(
    pred_mrcg_df = pred_mrcg_df,
    pred_other_df = pred_lstm_df,
    baseline_name = "LSTM",
    pred_col = "y_hat_lstm"
  )
}

if (!is.null(pred_gru_df)) {
  dm_rows[[length(dm_rows) + 1L]] <- run_dm_vs_mrcg(
    pred_mrcg_df = pred_mrcg_df,
    pred_other_df = pred_gru_df,
    baseline_name = "GRU",
    pred_col = "y_hat_gru"
  )
}

dm_rows[[length(dm_rows) + 1L]] <- run_dm_vs_mrcg(
  pred_mrcg_df = pred_mrcg_df,
  pred_other_df = pred_rf_df,
  baseline_name = "RF (lags)",
  pred_col = "y_hat_rf",
  force_aligned_n_in_label = TRUE
)

dm_table <- dplyr::bind_rows(dm_rows)

cat("\nDiebold-Mariano summary:\n")
print(dm_table)

# Save CSV
write.csv(
  dm_table,
  file.path(cfg$out_dir, "dm_tests_vs_mrcg.csv"),
  row.names = FALSE
)

# Paper-style LaTeX table
dm_table_latex <- dm_table %>%
  dplyr::transmute(
    Comparison = Comparison,
    Statistic = sprintf("%.4f", Statistic),
    `p-value` = sprintf("%.6f", p_value)
  )

latex_code_dm <- knitr::kable(
  dm_table_latex,
  format = "latex",
  booktabs = TRUE,
  caption = "Diebold--Mariano tests vs. MRCG-LSTM (h=1). Negative statistics favor MRCG-LSTM.",
  label = "tab:dm_tests_vs_mrcg"
)

writeLines(
  latex_code_dm,
  file.path(cfg$out_dir, "Table_DM_vs_MRCG.tex")
)

cat("\nSaved:\n")
cat(" -", file.path(cfg$out_dir, "dm_tests_vs_mrcg.csv"), "\n")
cat(" -", file.path(cfg$out_dir, "Table_DM_vs_MRCG.tex"), "\n")

# =========================
# 10) Ljung--Box residual diagnostics for MRCG-LSTM
# =========================
# Purpose: assess whether the final MRCG-LSTM test residuals retain
# systematic autocorrelation.
# This block completes the residual-diagnostic part of the procedure
# summarized as Algorithm 1 in the paper by computing the Ljung--Box
# p-values reported for the proposed model on the aligned test set.

if (!requireNamespace("knitr", quietly = TRUE)) {
  stop("Please install the package 'knitr' to export the LaTeX table.")
}

library(dplyr)
library(tibble)
library(knitr)

stopifnot(exists("pred_mrcg_df"))

# Residuals from the proposed model on the aligned test set
res_mrcg <- pred_mrcg_df$y_true - pred_mrcg_df$y_hat_mrcg

# Lags evaluated in the residual diagnostic table
lb_lags <- c(5, 10, 20)

# Compute Ljung--Box test p-values
lb_tab <- bind_rows(
  lapply(lb_lags, function(L) {
    test_out <- Box.test(
      res_mrcg,
      lag = L,
      type = "Ljung-Box"
    )

    tibble(
      Lag = L,
      p_value = unname(test_out$p.value)
    )
  })
)

cat("
Ljung-Box table:
")
print(lb_tab)

# Formatted version for display / LaTeX export
lb_tab_fmt <- lb_tab %>%
  mutate(
    Lag = as.character(Lag),
    p_value = sprintf("%.6f", p_value)
  )

# Save CSV
write.csv(
  lb_tab,
  file.path(cfg$out_dir, "ljung_box_mrcg_residuals.csv"),
  row.names = FALSE
)

# Export LaTeX table
latex_code_lb <- knitr::kable(
  lb_tab_fmt,
  format = "latex",
  booktabs = TRUE,
  caption = "Ljung--Box $p$-values for MRCG-LSTM residuals (aligned test set).",
  label = "tab:ljung_box_mrcg",
  align = c("c", "c"),
  escape = FALSE
)

writeLines(
  latex_code_lb,
  file.path(cfg$out_dir, "Table_LjungBox_MRCG_Residuals.tex")
)

cat("
Saved:
")
cat(" -", file.path(cfg$out_dir, "ljung_box_mrcg_residuals.csv"), "
")
cat(" -", file.path(cfg$out_dir, "Table_LjungBox_MRCG_Residuals.tex"), "
")

# END of the validation-based selection and final evaluation procedure
# summarized as Algorithm 1 in the paper.

# =========================
# 11) Session information for reproducibility
# =========================
# Purpose: save package/session information so that readers can document
# the software environment used to run the empirical pipeline.

writeLines(capture.output(sessionInfo()), file.path(cfg$out_dir, "sessionInfo.txt"))

cat("\nAll done.\n")
cat("Outputs saved under:", cfg$out_dir, "\n")

