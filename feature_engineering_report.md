# Feature Engineering Report

## Source Feature Review

- Source dataset: `enhanced_farm_prices_dataset.csv`
- Source shape: `64` rows x `28` columns
- Source date range: `2021-01-15` to `2026-04-15`
- Existing target columns: `maize_price_ngn`, `onions_price_ngn`, `tomatoes_price_ngn`.
- Existing calendar features: `year`, `month`, `time_idx`, `month_sin`, `month_cos`, rainy/planting/harvest season indicators.
- Existing external features: Port Harcourt weather, CBN inflation, CBN official USD/NGN rate, PMS petrol price, and World Bank food price index features.

## Additional Features Needed

The enriched dataset already had external covariates, but it lacked explicit history-aware features needed by many forecasting workflows. I added lag, rolling, percentage-change, and momentum features using only information available before the prediction month. I also added quarterly cyclical encodings and start/end-of-year flags.

## Engineered Feature Families

| feature_type           | count |
| ---------------------- | ----- |
| exogenous_lag          | 16    |
| target_lag             | 15    |
| target_rolling_mean    | 9     |
| target_rolling_std     | 9     |
| target_pct_change      | 9     |
| exogenous_rolling_mean | 8     |
| target_momentum        | 6     |

### Target History Features

- Lags: `[1, 2, 3, 6, 12]` months for each target.
- Rolling means/stds: shifted rolling windows `[3, 6, 12]` months for each target.
- Lagged percentage changes: `[1, 3, 12]` months for each target.
- Momentum: previous-month value minus value `[3, 6]` months earlier.

These features help models capture autoregressive memory, trend smoothing, volatility, acceleration, and short-term directional changes.

### Exogenous History Features

- Key exogenous columns lagged by `[1, 3]` months and smoothed with 3-month shifted rolling means.
- This is useful because future weather, inflation, exchange-rate, fuel, and food-index values may not be known at forecast time unless supplied by another forecast or scenario.

### Calendar and Seasonal Encoding

- Existing `month_sin` and `month_cos` were retained because they encode seasonality without an artificial December-January discontinuity.
- Added `quarter`, `quarter_sin`, `quarter_cos`, `is_start_of_year`, and `is_end_of_year` to capture quarterly and boundary effects.

## Leakage Controls

- All target lag, rolling, percentage-change, and momentum features are shifted so they do not use the current target value as an input feature.
- Chronological splits were assigned after feature creation and missing lookback rows were removed.
- Neural normalization parameters were fitted on the training split only, then applied to validation/test rows.
- ARIMA data was intentionally left unscaled because ARIMA/SARIMAX models generally operate on the original scale and handle differencing internally.

## Dropped Rows

- The initial warm-up rows were removed because long lookback features are unavailable at the beginning of the series.
- The most demanding feature is lagged 12-month percentage change, which requires both `t-1` and `t-13`; this makes `2022-02-15` the first fully usable row.
- Model-ready date range: `2022-02-15` to `2026-04-15`.

## Chronological Split

|            | rows | start_date | end_date   |
| ---------- | ---- | ---------- | ---------- |
| test       | 8    | 2025-09-15 | 2026-04-15 |
| train      | 35   | 2022-02-15 | 2024-12-15 |
| validation | 8    | 2025-01-15 | 2025-08-15 |

The split is approximately 70/15/15 after the 12-month lookback warm-up. No random splitting was used.

## Output Datasets

- `arima_dataset.csv`: `51` rows x `106` columns. Unscaled wide dataset with raw targets, exogenous variables, and engineered history features for ARIMA/SARIMAX-style workflows.
- `lstm_dataset.csv`: `51` rows x `107` columns. Wide chronological dataset with raw targets plus train-only z-score scaled continuous features for sliding-window LSTM preparation.
- `informer_dataset.csv`: `153` rows x `90` columns. Long panel dataset with one row per date/commodity, commodity IDs, generic target-history columns, shared covariates, and scaled target values for Informer-style global sequence modeling.

## Scaling

- Scaled continuous columns count: `90`.
- Scaling formula: `(value - training_mean) / training_std`.
- Scaling parameters saved to `outputs/feature_engineering/scaling_parameters.csv`.
- Binary indicators and cyclical sin/cos encodings were not rescaled because they are already bounded/interpretable.

## Feature Detail

| feature                                       | type                   | source                         | lookback_months | description                                                                                                                     |
| --------------------------------------------- | ---------------------- | ------------------------------ | --------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| maize_price_ngn_lag_1                         | target_lag             | maize_price_ngn                | 1               | 1-month lag of maize_price_ngn; gives the model recent price memory without using current/future target values.                 |
| maize_price_ngn_lag_2                         | target_lag             | maize_price_ngn                | 2               | 2-month lag of maize_price_ngn; gives the model recent price memory without using current/future target values.                 |
| maize_price_ngn_lag_3                         | target_lag             | maize_price_ngn                | 3               | 3-month lag of maize_price_ngn; gives the model recent price memory without using current/future target values.                 |
| maize_price_ngn_lag_6                         | target_lag             | maize_price_ngn                | 6               | 6-month lag of maize_price_ngn; gives the model recent price memory without using current/future target values.                 |
| maize_price_ngn_lag_12                        | target_lag             | maize_price_ngn                | 12              | 12-month lag of maize_price_ngn; gives the model recent price memory without using current/future target values.                |
| maize_price_ngn_rolling_mean_3                | target_rolling_mean    | maize_price_ngn                | 3               | Mean of the previous 3 monthly maize_price_ngn values; smooths short-term noise and captures local trend.                       |
| maize_price_ngn_rolling_std_3                 | target_rolling_std     | maize_price_ngn                | 3               | Standard deviation of the previous 3 monthly maize_price_ngn values; captures recent volatility.                                |
| maize_price_ngn_rolling_mean_6                | target_rolling_mean    | maize_price_ngn                | 6               | Mean of the previous 6 monthly maize_price_ngn values; smooths short-term noise and captures local trend.                       |
| maize_price_ngn_rolling_std_6                 | target_rolling_std     | maize_price_ngn                | 6               | Standard deviation of the previous 6 monthly maize_price_ngn values; captures recent volatility.                                |
| maize_price_ngn_rolling_mean_12               | target_rolling_mean    | maize_price_ngn                | 12              | Mean of the previous 12 monthly maize_price_ngn values; smooths short-term noise and captures local trend.                      |
| maize_price_ngn_rolling_std_12                | target_rolling_std     | maize_price_ngn                | 12              | Standard deviation of the previous 12 monthly maize_price_ngn values; captures recent volatility.                               |
| maize_price_ngn_pct_change_1m_lagged_pct      | target_pct_change      | maize_price_ngn                | 2               | Lagged 1-month percentage change for maize_price_ngn; measures prior acceleration without using the current target.             |
| maize_price_ngn_pct_change_3m_lagged_pct      | target_pct_change      | maize_price_ngn                | 4               | Lagged 3-month percentage change for maize_price_ngn; measures prior acceleration without using the current target.             |
| maize_price_ngn_pct_change_12m_lagged_pct     | target_pct_change      | maize_price_ngn                | 13              | Lagged 12-month percentage change for maize_price_ngn; measures prior acceleration without using the current target.            |
| maize_price_ngn_momentum_3m                   | target_momentum        | maize_price_ngn                | 4               | Difference between last month's maize_price_ngn and its value 4 months back; captures recent directional momentum.              |
| maize_price_ngn_momentum_6m                   | target_momentum        | maize_price_ngn                | 7               | Difference between last month's maize_price_ngn and its value 7 months back; captures recent directional momentum.              |
| onions_price_ngn_lag_1                        | target_lag             | onions_price_ngn               | 1               | 1-month lag of onions_price_ngn; gives the model recent price memory without using current/future target values.                |
| onions_price_ngn_lag_2                        | target_lag             | onions_price_ngn               | 2               | 2-month lag of onions_price_ngn; gives the model recent price memory without using current/future target values.                |
| onions_price_ngn_lag_3                        | target_lag             | onions_price_ngn               | 3               | 3-month lag of onions_price_ngn; gives the model recent price memory without using current/future target values.                |
| onions_price_ngn_lag_6                        | target_lag             | onions_price_ngn               | 6               | 6-month lag of onions_price_ngn; gives the model recent price memory without using current/future target values.                |
| onions_price_ngn_lag_12                       | target_lag             | onions_price_ngn               | 12              | 12-month lag of onions_price_ngn; gives the model recent price memory without using current/future target values.               |
| onions_price_ngn_rolling_mean_3               | target_rolling_mean    | onions_price_ngn               | 3               | Mean of the previous 3 monthly onions_price_ngn values; smooths short-term noise and captures local trend.                      |
| onions_price_ngn_rolling_std_3                | target_rolling_std     | onions_price_ngn               | 3               | Standard deviation of the previous 3 monthly onions_price_ngn values; captures recent volatility.                               |
| onions_price_ngn_rolling_mean_6               | target_rolling_mean    | onions_price_ngn               | 6               | Mean of the previous 6 monthly onions_price_ngn values; smooths short-term noise and captures local trend.                      |
| onions_price_ngn_rolling_std_6                | target_rolling_std     | onions_price_ngn               | 6               | Standard deviation of the previous 6 monthly onions_price_ngn values; captures recent volatility.                               |
| onions_price_ngn_rolling_mean_12              | target_rolling_mean    | onions_price_ngn               | 12              | Mean of the previous 12 monthly onions_price_ngn values; smooths short-term noise and captures local trend.                     |
| onions_price_ngn_rolling_std_12               | target_rolling_std     | onions_price_ngn               | 12              | Standard deviation of the previous 12 monthly onions_price_ngn values; captures recent volatility.                              |
| onions_price_ngn_pct_change_1m_lagged_pct     | target_pct_change      | onions_price_ngn               | 2               | Lagged 1-month percentage change for onions_price_ngn; measures prior acceleration without using the current target.            |
| onions_price_ngn_pct_change_3m_lagged_pct     | target_pct_change      | onions_price_ngn               | 4               | Lagged 3-month percentage change for onions_price_ngn; measures prior acceleration without using the current target.            |
| onions_price_ngn_pct_change_12m_lagged_pct    | target_pct_change      | onions_price_ngn               | 13              | Lagged 12-month percentage change for onions_price_ngn; measures prior acceleration without using the current target.           |
| onions_price_ngn_momentum_3m                  | target_momentum        | onions_price_ngn               | 4               | Difference between last month's onions_price_ngn and its value 4 months back; captures recent directional momentum.             |
| onions_price_ngn_momentum_6m                  | target_momentum        | onions_price_ngn               | 7               | Difference between last month's onions_price_ngn and its value 7 months back; captures recent directional momentum.             |
| tomatoes_price_ngn_lag_1                      | target_lag             | tomatoes_price_ngn             | 1               | 1-month lag of tomatoes_price_ngn; gives the model recent price memory without using current/future target values.              |
| tomatoes_price_ngn_lag_2                      | target_lag             | tomatoes_price_ngn             | 2               | 2-month lag of tomatoes_price_ngn; gives the model recent price memory without using current/future target values.              |
| tomatoes_price_ngn_lag_3                      | target_lag             | tomatoes_price_ngn             | 3               | 3-month lag of tomatoes_price_ngn; gives the model recent price memory without using current/future target values.              |
| tomatoes_price_ngn_lag_6                      | target_lag             | tomatoes_price_ngn             | 6               | 6-month lag of tomatoes_price_ngn; gives the model recent price memory without using current/future target values.              |
| tomatoes_price_ngn_lag_12                     | target_lag             | tomatoes_price_ngn             | 12              | 12-month lag of tomatoes_price_ngn; gives the model recent price memory without using current/future target values.             |
| tomatoes_price_ngn_rolling_mean_3             | target_rolling_mean    | tomatoes_price_ngn             | 3               | Mean of the previous 3 monthly tomatoes_price_ngn values; smooths short-term noise and captures local trend.                    |
| tomatoes_price_ngn_rolling_std_3              | target_rolling_std     | tomatoes_price_ngn             | 3               | Standard deviation of the previous 3 monthly tomatoes_price_ngn values; captures recent volatility.                             |
| tomatoes_price_ngn_rolling_mean_6             | target_rolling_mean    | tomatoes_price_ngn             | 6               | Mean of the previous 6 monthly tomatoes_price_ngn values; smooths short-term noise and captures local trend.                    |
| tomatoes_price_ngn_rolling_std_6              | target_rolling_std     | tomatoes_price_ngn             | 6               | Standard deviation of the previous 6 monthly tomatoes_price_ngn values; captures recent volatility.                             |
| tomatoes_price_ngn_rolling_mean_12            | target_rolling_mean    | tomatoes_price_ngn             | 12              | Mean of the previous 12 monthly tomatoes_price_ngn values; smooths short-term noise and captures local trend.                   |
| tomatoes_price_ngn_rolling_std_12             | target_rolling_std     | tomatoes_price_ngn             | 12              | Standard deviation of the previous 12 monthly tomatoes_price_ngn values; captures recent volatility.                            |
| tomatoes_price_ngn_pct_change_1m_lagged_pct   | target_pct_change      | tomatoes_price_ngn             | 2               | Lagged 1-month percentage change for tomatoes_price_ngn; measures prior acceleration without using the current target.          |
| tomatoes_price_ngn_pct_change_3m_lagged_pct   | target_pct_change      | tomatoes_price_ngn             | 4               | Lagged 3-month percentage change for tomatoes_price_ngn; measures prior acceleration without using the current target.          |
| tomatoes_price_ngn_pct_change_12m_lagged_pct  | target_pct_change      | tomatoes_price_ngn             | 13              | Lagged 12-month percentage change for tomatoes_price_ngn; measures prior acceleration without using the current target.         |
| tomatoes_price_ngn_momentum_3m                | target_momentum        | tomatoes_price_ngn             | 4               | Difference between last month's tomatoes_price_ngn and its value 4 months back; captures recent directional momentum.           |
| tomatoes_price_ngn_momentum_6m                | target_momentum        | tomatoes_price_ngn             | 7               | Difference between last month's tomatoes_price_ngn and its value 7 months back; captures recent directional momentum.           |
| avg_temperature_c_lag_1                       | exogenous_lag          | avg_temperature_c              | 1               | 1-month lag of avg_temperature_c; useful when future same-month exogenous values are unavailable at forecast time.              |
| avg_temperature_c_lag_3                       | exogenous_lag          | avg_temperature_c              | 3               | 3-month lag of avg_temperature_c; useful when future same-month exogenous values are unavailable at forecast time.              |
| avg_temperature_c_rolling_mean_3              | exogenous_rolling_mean | avg_temperature_c              | 3               | Mean of the previous 3 monthly avg_temperature_c values; smooths noisy external covariates.                                     |
| rainfall_mm_lag_1                             | exogenous_lag          | rainfall_mm                    | 1               | 1-month lag of rainfall_mm; useful when future same-month exogenous values are unavailable at forecast time.                    |
| rainfall_mm_lag_3                             | exogenous_lag          | rainfall_mm                    | 3               | 3-month lag of rainfall_mm; useful when future same-month exogenous values are unavailable at forecast time.                    |
| rainfall_mm_rolling_mean_3                    | exogenous_rolling_mean | rainfall_mm                    | 3               | Mean of the previous 3 monthly rainfall_mm values; smooths noisy external covariates.                                           |
| relative_humidity_pct_lag_1                   | exogenous_lag          | relative_humidity_pct          | 1               | 1-month lag of relative_humidity_pct; useful when future same-month exogenous values are unavailable at forecast time.          |
| relative_humidity_pct_lag_3                   | exogenous_lag          | relative_humidity_pct          | 3               | 3-month lag of relative_humidity_pct; useful when future same-month exogenous values are unavailable at forecast time.          |
| relative_humidity_pct_rolling_mean_3          | exogenous_rolling_mean | relative_humidity_pct          | 3               | Mean of the previous 3 monthly relative_humidity_pct values; smooths noisy external covariates.                                 |
| inflation_yoy_pct_lag_1                       | exogenous_lag          | inflation_yoy_pct              | 1               | 1-month lag of inflation_yoy_pct; useful when future same-month exogenous values are unavailable at forecast time.              |
| inflation_yoy_pct_lag_3                       | exogenous_lag          | inflation_yoy_pct              | 3               | 3-month lag of inflation_yoy_pct; useful when future same-month exogenous values are unavailable at forecast time.              |
| inflation_yoy_pct_rolling_mean_3              | exogenous_rolling_mean | inflation_yoy_pct              | 3               | Mean of the previous 3 monthly inflation_yoy_pct values; smooths noisy external covariates.                                     |
| food_inflation_yoy_pct_lag_1                  | exogenous_lag          | food_inflation_yoy_pct         | 1               | 1-month lag of food_inflation_yoy_pct; useful when future same-month exogenous values are unavailable at forecast time.         |
| food_inflation_yoy_pct_lag_3                  | exogenous_lag          | food_inflation_yoy_pct         | 3               | 3-month lag of food_inflation_yoy_pct; useful when future same-month exogenous values are unavailable at forecast time.         |
| food_inflation_yoy_pct_rolling_mean_3         | exogenous_rolling_mean | food_inflation_yoy_pct         | 3               | Mean of the previous 3 monthly food_inflation_yoy_pct values; smooths noisy external covariates.                                |
| usd_ngn_official_avg_rate_lag_1               | exogenous_lag          | usd_ngn_official_avg_rate      | 1               | 1-month lag of usd_ngn_official_avg_rate; useful when future same-month exogenous values are unavailable at forecast time.      |
| usd_ngn_official_avg_rate_lag_3               | exogenous_lag          | usd_ngn_official_avg_rate      | 3               | 3-month lag of usd_ngn_official_avg_rate; useful when future same-month exogenous values are unavailable at forecast time.      |
| usd_ngn_official_avg_rate_rolling_mean_3      | exogenous_rolling_mean | usd_ngn_official_avg_rate      | 3               | Mean of the previous 3 monthly usd_ngn_official_avg_rate values; smooths noisy external covariates.                             |
| pms_petrol_price_ngn_per_litre_lag_1          | exogenous_lag          | pms_petrol_price_ngn_per_litre | 1               | 1-month lag of pms_petrol_price_ngn_per_litre; useful when future same-month exogenous values are unavailable at forecast time. |
| pms_petrol_price_ngn_per_litre_lag_3          | exogenous_lag          | pms_petrol_price_ngn_per_litre | 3               | 3-month lag of pms_petrol_price_ngn_per_litre; useful when future same-month exogenous values are unavailable at forecast time. |
| pms_petrol_price_ngn_per_litre_rolling_mean_3 | exogenous_rolling_mean | pms_petrol_price_ngn_per_litre | 3               | Mean of the previous 3 monthly pms_petrol_price_ngn_per_litre values; smooths noisy external covariates.                        |
| worldbank_food_price_index_lag_1              | exogenous_lag          | worldbank_food_price_index     | 1               | 1-month lag of worldbank_food_price_index; useful when future same-month exogenous values are unavailable at forecast time.     |
| worldbank_food_price_index_lag_3              | exogenous_lag          | worldbank_food_price_index     | 3               | 3-month lag of worldbank_food_price_index; useful when future same-month exogenous values are unavailable at forecast time.     |
| worldbank_food_price_index_rolling_mean_3     | exogenous_rolling_mean | worldbank_food_price_index     | 3               | Mean of the previous 3 monthly worldbank_food_price_index values; smooths noisy external covariates.                            |

## Recommendations Before Model Training

- Build sliding windows chronologically; do not shuffle before constructing sequences.
- For validation/test windows, allow historical context from previous splits only as past context, not as labels for training.
- Decide forecast horizon before final supervised target construction, for example 1-month-ahead or multi-step 3/6/12-month forecasting.
- If using future exogenous variables, either supply real forecasts/scenarios or restrict future inputs to known calendar features and lagged observed covariates.
- Consider target-specific scaling or log transforms if model residuals remain heteroscedastic, especially for maize because its scale differs greatly from onions and tomatoes.
- Keep `arima_dataset.csv` unscaled; use differencing and seasonal order selection during ARIMA modeling rather than pre-normalizing.
- Review the 2026 test segment carefully because it covers only January-April.