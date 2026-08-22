# Informer Forecasting Report

## Implementation

- Used the existing PyTorch implementation from `zhouhaoyi/Informer2020`, downloaded into `external/Informer2020`.
- The model class imported was `models.model.Informer`; the Informer architecture was not implemented from scratch.
- Attention type: ProbSparse attention (`attn='prob'`).

## Dataset Preparation

- Source dataset: `informer_dataset.csv`.
- The long commodity panel was pivoted into a monthly multivariate sequence with three target outputs: maize, onions, tomatoes.
- Prediction horizon: `1` month.
- Decoder input uses the previous `label_len` months plus known covariates for the prediction month, with target channels zeroed for the prediction step.
- Target row split determines train/validation/test assignment.

## Best Hyperparameters

| batch_size | max_epochs | patience | min_delta | weight_decay | factor | e_layers | d_layers | dropout | seq_len | label_len | d_model | n_heads | d_ff | lr    | config_id | train_sequences | validation_sequences | epochs_run | best_epoch | best_val_loss       | validation_MAE     | validation_RMSE  | validation_MAPE    | maize_validation_MAE | maize_validation_RMSE | maize_validation_MAPE | onions_validation_MAE | onions_validation_RMSE | onions_validation_MAPE | tomatoes_validation_MAE | tomatoes_validation_RMSE | tomatoes_validation_MAPE |
| ---------- | ---------- | -------- | --------- | ------------ | ------ | -------- | -------- | ------- | ------- | --------- | ------- | ------- | ---- | ----- | --------- | --------------- | -------------------- | ---------- | ---------- | ------------------- | ------------------ | ---------------- | ------------------ | -------------------- | --------------------- | --------------------- | --------------------- | ---------------------- | ---------------------- | ----------------------- | ------------------------ | ------------------------ |
| 8.0        | 100.0      | 12.0     | 1e-05     | 0.0001       | 3.0    | 1.0      | 1.0      | 0.1     | 6.0     | 3.0       | 16.0    | 2.0     | 32.0 | 0.003 | 1.0       | 29.0            | 8.0                  | 35.0       | 23.0       | 0.23053927719593048 | 307.45907339309406 | 501.884110743277 | 20.937922575970592 | 833.8897707953515    | 865.9076906858008     | 37.606092693546515    | 55.843799041071975    | 60.88653362192923      | 14.470006482934227     | 32.64365034285871       | 46.472390560406296       | 10.737668551431032       |

Input feature count: `41`.
Sequence summary: `{'seq_len': 6, 'label_len': 3, 'pred_len': 1, 'train_sequences': 29, 'validation_sequences': 8, 'test_sequences': 8}`.

## Training Process

- Optimizer: AdamW.
- Loss: MSE on scaled targets.
- Early stopping monitored validation loss.
- Hyperparameter tuning selected the configuration with the lowest validation RMSE on raw-scale prices.

## Tuning Results

| batch_size | max_epochs | patience | min_delta | weight_decay | factor | e_layers | d_layers | dropout | seq_len | label_len | d_model | n_heads | d_ff | lr    | config_id | train_sequences | validation_sequences | epochs_run | best_epoch | best_val_loss | validation_MAE | validation_RMSE | validation_MAPE | maize_validation_MAE | maize_validation_RMSE | maize_validation_MAPE | onions_validation_MAE | onions_validation_RMSE | onions_validation_MAPE | tomatoes_validation_MAE | tomatoes_validation_RMSE | tomatoes_validation_MAPE |
| ---------- | ---------- | -------- | --------- | ------------ | ------ | -------- | -------- | ------- | ------- | --------- | ------- | ------- | ---- | ----- | --------- | --------------- | -------------------- | ---------- | ---------- | ------------- | -------------- | --------------- | --------------- | -------------------- | --------------------- | --------------------- | --------------------- | ---------------------- | ---------------------- | ----------------------- | ------------------------ | ------------------------ |
| 8.0        | 100.0      | 12.0     | 1e-05     | 0.0001       | 3.0    | 1.0      | 1.0      | 0.1     | 6.0     | 3.0       | 16.0    | 2.0     | 32.0 | 0.003 | 1.0       | 29.0            | 8.0                  | 35.0       | 23.0       | 0.230539      | 307.459073     | 501.884111      | 20.937923       | 833.889771           | 865.907691            | 37.606093             | 55.843799             | 60.886534              | 14.470006              | 32.64365                | 46.472391                | 10.737669                |
| 8.0        | 100.0      | 12.0     | 1e-05     | 0.0001       | 3.0    | 1.0      | 1.0      | 0.1     | 12.0    | 6.0       | 16.0    | 2.0     | 32.0 | 0.003 | 3.0       | 23.0            | 8.0                  | 19.0       | 7.0        | 0.330055      | 476.694898     | 775.928463      | 31.127292       | 1324.206193          | 1340.470071           | 60.294473             | 62.73477              | 79.551341              | 18.315984              | 43.143732               | 54.831672                | 14.77142                 |
| 8.0        | 100.0      | 12.0     | 1e-05     | 0.0001       | 3.0    | 1.0      | 1.0      | 0.1     | 6.0     | 3.0       | 32.0    | 4.0     | 64.0 | 0.003 | 2.0       | 29.0            | 8.0                  | 30.0       | 18.0       | 0.25528       | 432.838184     | 791.818081      | 28.533          | 1198.73538           | 1368.424005           | 56.564517             | 76.162351             | 85.602202              | 20.656172              | 23.616821               | 31.868856                | 8.37831                  |
| 8.0        | 100.0      | 12.0     | 1e-05     | 0.0001       | 3.0    | 1.0      | 1.0      | 0.1     | 12.0    | 6.0       | 32.0    | 4.0     | 64.0 | 0.001 | 4.0       | 23.0            | 8.0                  | 29.0       | 17.0       | 0.439362      | 808.035333     | 1553.364432     | 48.91029        | 2299.202055          | 2688.000582           | 105.366223            | 78.527593             | 103.033262             | 23.801641              | 46.376351               | 53.480749                | 17.563008                |

## Best Training History

| epoch | train_loss | val_loss |
| ----- | ---------- | -------- |
| 21.0  | 0.079729   | 0.248969 |
| 22.0  | 0.071941   | 0.23079  |
| 23.0  | 0.062121   | 0.230539 |
| 24.0  | 0.05824    | 0.231634 |
| 25.0  | 0.059488   | 0.252547 |
| 26.0  | 0.066283   | 0.29288  |
| 27.0  | 0.061335   | 0.273778 |
| 28.0  | 0.050527   | 0.288608 |
| 29.0  | 0.05605    | 0.286698 |
| 30.0  | 0.047426   | 0.279239 |
| 31.0  | 0.04009    | 0.283194 |
| 32.0  | 0.034604   | 0.32708  |
| 33.0  | 0.062894   | 0.304385 |
| 34.0  | 0.028104   | 0.286454 |
| 35.0  | 0.040443   | 0.290881 |

## Test Performance

| commodity     | MAE         | RMSE        | MAPE      | test_rows | test_start | test_end   |
| ------------- | ----------- | ----------- | --------- | --------- | ---------- | ---------- |
| maize         | 1283.202516 | 1438.395696 | 83.162312 | 8         | 2025-09-15 | 2026-04-15 |
| onions        | 118.18059   | 136.783181  | 36.85578  | 8         | 2025-09-15 | 2026-04-15 |
| tomatoes      | 38.809321   | 42.904758   | 18.669641 | 8         | 2025-09-15 | 2026-04-15 |
| overall_macro | 480.064142  | 834.572273  | 46.229245 | 24        | 2025-09-15 | 2026-04-15 |

## Strengths

- Uses an existing Informer implementation with ProbSparse attention.
- Supports encoder-decoder sequence forecasting with known future calendar/exogenous covariates.
- Multi-output setup lets the model learn shared structure across commodities.

## Weaknesses

- The dataset is very small for an Informer/Transformer model.
- Prediction horizon is one month; longer horizons should be tested separately.
- Future unknown exogenous variables must be forecast or scenario-supplied for real deployment.
- Results may be unstable because validation/test contain only eight monthly target dates each.

## Saved Artifacts

- Best model: `outputs/informer/models/informer_best_model.pt`.
- Predictions: `outputs/informer/predictions/informer_test_predictions.csv`.
- Metrics: `outputs/informer/informer_metrics.csv`.
- Plots: `outputs/informer/plots/*`.
- Training history: `outputs/informer/history/informer_best_training_history.csv`.