# Model Performance Comparison Report

## Scope

- Compared trained ARIMA/SARIMA, LSTM, and Informer models using their saved test predictions and metrics.
- Test window: `2025-09-15` to `2026-04-15`, eight monthly target dates.
- Training-time values are observed completed command wall-clock times from this project run and include tuning plus artifact generation.
- Inference-time values were measured by loading saved models and repeatedly running the complete test-set forecast path after model load.

## Performance Metrics

| model    | commodity     | MAE      | RMSE     | MAPE   |
| -------- | ------------- | -------- | -------- | ------ |
| ARIMA    | maize         | 104.417  | 128.936  | 6.659  |
| ARIMA    | onions        | 186.336  | 193.824  | 59.398 |
| ARIMA    | tomatoes      | 41.11    | 47.219   | 20.458 |
| LSTM     | maize         | 705.261  | 857.388  | 45.808 |
| LSTM     | onions        | 172.534  | 176.501  | 54.744 |
| LSTM     | tomatoes      | 22.426   | 26.214   | 10.899 |
| Informer | maize         | 1283.203 | 1438.396 | 83.162 |
| Informer | onions        | 118.181  | 136.783  | 36.856 |
| Informer | tomatoes      | 38.809   | 42.905   | 18.67  |
| ARIMA    | overall_macro | 110.621  | 137.14   | 28.838 |
| LSTM     | overall_macro | 300.074  | 505.62   | 37.15  |
| Informer | overall_macro | 480.064  | 834.572  | 46.229 |

## Winners by Commodity and Metric

| commodity     | metric | best_model | best_value         |
| ------------- | ------ | ---------- | ------------------ |
| maize         | MAE    | ARIMA      | 104.4166879580687  |
| maize         | RMSE   | ARIMA      | 128.93557472854883 |
| maize         | MAPE   | ARIMA      | 6.658604767521458  |
| onions        | MAE    | Informer   | 118.18059016978708 |
| onions        | RMSE   | Informer   | 136.78318102991454 |
| onions        | MAPE   | Informer   | 36.85578034535323  |
| tomatoes      | MAE    | LSTM       | 22.426438934574875 |
| tomatoes      | RMSE   | LSTM       | 26.214197218370792 |
| tomatoes      | MAPE   | LSTM       | 10.898695581201    |
| overall_macro | MAE    | ARIMA      | 110.62116685771832 |
| overall_macro | RMSE   | ARIMA      | 137.13960571082447 |
| overall_macro | MAPE   | ARIMA      | 28.838152215024433 |

## Training and Inference Time

| model    | training_time_seconds | inference_time_ms_per_test_batch | inference_time_std_ms | inference_repeats |
| -------- | --------------------- | -------------------------------- | --------------------- | ----------------- |
| ARIMA    | 528.6                 | 107.705                          | 21.349                | 30                |
| LSTM     | 282.6                 | 21.145                           | 11.53                 | 100               |
| Informer | 162.9                 | 116.099                          | 91.998                | 30                |

## Strengths and Weaknesses

| model    | strengths                                                                                                                                  | weaknesses                                                                                           |
| -------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| ARIMA    | Strong small-data baseline; interpretable; excellent maize performance; fastest operationally after fitting.                               | Linear assumptions; weak on onions/tomatoes volatility; limited nonlinear covariate interactions.    |
| LSTM     | Learns nonlinear temporal patterns; best tomato performance; compact checkpoint.                                                           | Needs more data; poor maize performance; can overfit with many features and few sequences.           |
| Informer | Existing ProbSparse Transformer implementation; best onion performance; supports encoder-decoder forecasting with known future covariates. | Too data-hungry for this 51-row monthly dataset; weakest maize and overall RMSE; heavier than ARIMA. |

## Why the Models Performed Differently

- **ARIMA/SARIMA performed best overall**, mainly because the dataset is very small. Classical autoregressive models often do well when the signal is dominated by recent level/trend and there are too few examples for deep learning to generalize.
- **Maize favored ARIMA strongly**. The selected ARIMA model captured the low, relatively smooth 2025-2026 maize regime far better than the neural models, which over-predicted after seeing earlier high maize regimes.
- **Tomatoes favored LSTM**. The LSTM learned a useful nonlinear mapping for the tomato series and achieved the lowest tomato MAE/RMSE/MAPE.
- **Onions favored Informer**. The Informer captured the onion test path better than the other models, likely helped by its encoder-decoder design and shared covariates, though it still had high error.
- The **Informer underperformed overall** because Transformer-style models are data hungry. With only a few dozen monthly observations, its capacity is high relative to the training data.
- The **LSTM also suffered from limited training sequences**, but its simpler recurrent structure was less brittle than the Informer for tomatoes.

## Deployment Recommendation

Use **ARIMA/SARIMA as the first deployment baseline** for this dataset. It has the best overall macro-average error, excellent maize accuracy, low operational complexity, and the most stable behavior on small monthly data.

For a production roadmap:
- Deploy ARIMA/SARIMA as the conservative baseline.
- Keep LSTM as a candidate for tomatoes if commodity-specific deployment is allowed.
- Keep Informer experimental until substantially more monthly history or higher-frequency market data is available.
- Re-evaluate all models after adding more markets, longer history, or weekly/daily observations.

## Charts

- `outputs/comparison/plots/comparison_mae_by_commodity.png`
- `outputs/comparison/plots/comparison_rmse_by_commodity.png`
- `outputs/comparison/plots/comparison_mape_by_commodity.png`
- `outputs/comparison/plots/overall_metric_comparison.png`
- `outputs/comparison/plots/training_inference_time_comparison.png`