# ARIMA/SARIMA Training Report

## Dataset and Split

- Source dataset: `arima_dataset.csv`.
- Existing chronological split was used exactly as prepared.
- Train: `2022-02-15` to `2024-12-15`.
- Validation: `2025-01-15` to `2025-08-15`.
- Test: `2025-09-15` to `2026-04-15`.
- Parameter tuning used the validation split only. Final test forecasts were produced after refitting each chosen model on train + validation.

## Modeling Approach

- Used `statsmodels` SARIMAX, which supports ARIMA, seasonal ARIMA, and optional exogenous regressors.
- Tuned non-seasonal `(p,d,q)`, seasonal `(P,D,Q,12)`, log/no-log target transformation, and compact exogenous feature sets.
- Candidate exogenous sets were intentionally compact because the dataset has only 35 training rows and 8 validation rows.
- Engineered target lag columns were not used as SARIMAX exogenous regressors; SARIMAX models target history internally, and adding many target-derived regressors would be unstable on this small dataset.

## Chosen Parameters

| commodity | target_column      | order     | seasonal_order | transform | exog_set | exog_columns                                                                                      | validation_MAE     | validation_RMSE    | validation_MAPE    | final_aic           | final_bic           |
| --------- | ------------------ | --------- | -------------- | --------- | -------- | ------------------------------------------------------------------------------------------------- | ------------------ | ------------------ | ------------------ | ------------------- | ------------------- |
| maize     | maize_price_ngn    | (1, 1, 0) | (0, 0, 0, 12)  | log       | none     | none                                                                                              | 67.83014464137315  | 97.57309754808331  | 3.0079199230152223 | 62.051816647108836  | 67.19253284722176   |
| onions    | onions_price_ngn   | (0, 1, 0) | (0, 0, 0, 12)  | log       | calendar | month_sin, month_cos, rainy_season_indicator, planting_season_indicator, harvest_season_indicator | 101.43836279586947 | 113.35580380167661 | 28.58815650294062  | -15.480177404041768 | -3.4851729371116136 |
| tomatoes  | tomatoes_price_ngn | (1, 0, 1) | (1, 0, 0, 12)  | log       | calendar | month_sin, month_cos, rainy_season_indicator, planting_season_indicator, harvest_season_indicator | 25.80784148564404  | 32.5848412269587   | 9.565044854348354  | -32.02817992190063  | -18.016206105279075 |

## Test Performance

| commodity | target_column      | MAE                | RMSE               | MAPE               | test_start | test_end   | test_rows |
| --------- | ------------------ | ------------------ | ------------------ | ------------------ | ---------- | ---------- | --------- |
| maize     | maize_price_ngn    | 104.4166879580687  | 128.93557472854883 | 6.658604767521458  | 2025-09-15 | 2026-04-15 | 8         |
| onions    | onions_price_ngn   | 186.33645644196727 | 193.82413803702147 | 59.397521026609226 | 2025-09-15 | 2026-04-15 | 8         |
| tomatoes  | tomatoes_price_ngn | 41.110356173118994 | 47.21901573715436  | 20.45833085094261  | 2025-09-15 | 2026-04-15 | 8         |

## Validation Search Summary

| target             | valid_candidates | failed_candidates | best_validation_RMSE | best_validation_MAE | best_validation_MAPE |
| ------------------ | ---------------- | ----------------- | -------------------- | ------------------- | -------------------- |
| maize_price_ngn    | 90               | 0                 | 97.57309754808331    | 67.83014464137315   | 3.0079199230152223   |
| onions_price_ngn   | 90               | 0                 | 113.35580380167661   | 101.43836279586947  | 28.58815650294062    |
| tomatoes_price_ngn | 90               | 0                 | 32.5848412269587     | 25.80784148564404   | 9.565044854348354    |

## Strengths

- Chronological splits prevent random-split leakage.
- Validation-based parameter selection keeps the test split untouched until final evaluation.
- Seasonal monthly orders allow the model to test yearly seasonality.
- Optional log transformation helps stabilize variance and keep forecasts positive after inversion.
- Compact exogenous sets reduce overfitting risk relative to using all 100+ engineered columns.

## Weaknesses

- The usable model-ready sample is small: 35 train, 8 validation, and 8 test observations.
- Monthly SARIMA with period 12 has limited seasonal history available, so seasonal parameters may be fragile.
- Exogenous variables for the test period are observed values from the prepared dataset; for real future deployment, those covariates must be forecast or replaced by known calendar features.
- ARIMA/SARIMA is linear and may miss nonlinear interactions captured by LSTM/Informer models.
- 2026 test coverage is only January-April, so test metrics reflect a short horizon.

## Saved Artifacts

- Trained models: `outputs/arima/models/*_sarimax_results.pkl`.
- Model summaries: `outputs/arima/models/*_model_summary.txt`.
- Predictions: `outputs/arima/predictions/arima_test_predictions.csv` and per-commodity CSVs.
- Metrics: `outputs/arima/arima_metrics.csv`.
- Tuning logs: `outputs/arima/tuning/*_validation_grid.csv`.
- Actual vs predicted plots: `outputs/arima/plots/*_actual_vs_predicted.png`.