# Exploratory Data Analysis Report

## Dataset Overview

- Source file: `enhanced_farm_prices_dataset.csv`
- Shape: `64` rows x `28` columns
- Date range: `2021-01-15` to `2026-04-15`
- Duplicate dates: `0`
- Missing values: `0`
- Numeric columns: `27`
- Figures and supporting CSV tables are saved in this same directory.

## Columns and Data Types

|                                              | dtype          |
| -------------------------------------------- | -------------- |
| date                                         | datetime64[us] |
| maize_price_ngn                              | float64        |
| onions_price_ngn                             | float64        |
| tomatoes_price_ngn                           | float64        |
| year                                         | int64          |
| month                                        | int64          |
| time_idx                                     | int64          |
| month_sin                                    | float64        |
| month_cos                                    | float64        |
| rainy_season_indicator                       | int64          |
| planting_season_indicator                    | int64          |
| harvest_season_indicator                     | int64          |
| avg_temperature_c                            | float64        |
| rainfall_mm                                  | float64        |
| relative_humidity_pct                        | float64        |
| inflation_yoy_pct                            | float64        |
| inflation_12m_avg_pct                        | float64        |
| food_inflation_yoy_pct                       | float64        |
| food_inflation_12m_avg_pct                   | float64        |
| core_less_farm_produce_inflation_yoy_pct     | float64        |
| usd_ngn_official_avg_rate                    | float64        |
| usd_ngn_observation_days                     | int64          |
| pms_petrol_price_ngn_per_litre               | float64        |
| pms_petrol_inflation_yoy_pct                 | float64        |
| pms_petrol_price_trust_score                 | float64        |
| worldbank_food_price_index                   | float64        |
| worldbank_food_price_index_inflation_yoy_pct | float64        |
| worldbank_food_price_index_trust_score       | float64        |

## Summary Statistics for Commodity Prices

|        | maize_price_ngn | onions_price_ngn | tomatoes_price_ngn |
| ------ | --------------- | ---------------- | ------------------ |
| min    | 553.0           | 102.765          | 65.5               |
| max    | 11158.052       | 590.881          | 389.889            |
| mean   | 4668.046        | 230.956          | 156.961            |
| median | 2477.549        | 181.48           | 143.837            |
| std    | 3765.076        | 132.782          | 83.328             |

## Major Trends

- Maize prices are on a much larger numeric scale than onions and tomatoes, so the standardized movement plot is important for comparing directions.
- Maize has a high-price regime in 2021-2022, drops sharply in 2023, and stays much lower through 2024-April 2026.
- Onions and tomatoes generally climb into 2024-2025, then soften in early 2026.
- 2026 yearly averages are partial-year values because the dataset ends in April 2026.

Yearly average prices:

|        | maize_price_ngn | onions_price_ngn | tomatoes_price_ngn |
| ------ | --------------- | ---------------- | ------------------ |
| 2021.0 | 8202.116        | 114.782          | 83.099             |
| 2022.0 | 10008.458       | 125.907          | 83.137             |
| 2023.0 | 1834.007        | 160.546          | 118.495            |
| 2024.0 | 2343.193        | 346.622          | 224.23             |
| 2025.0 | 2001.449        | 386.914          | 265.106            |
| 2026.0 | 1521.068        | 290.979          | 189.182            |

## Seasonality

Monthly means, month-level boxplots, and rainy/planting/harvest indicators were reviewed.
| target             | seasonal_strength_month_mean_variance_share | highest_avg_month | lowest_avg_month |
| ------------------ | ------------------------------------------- | ----------------- | ---------------- |
| maize_price_ngn    | 0.0224                                      | 1                 | 2                |
| onions_price_ngn   | 0.052                                       | 10                | 5                |
| tomatoes_price_ngn | 0.0836                                      | 7                 | 2                |
- The seasonality signal is visible but limited by sample size: each calendar month has only 5-6 observations.
- Calendar indicators should be treated as prior assumptions, not direct observations of farm activity.

Monthly average prices:

|      | maize_price_ngn | onions_price_ngn | tomatoes_price_ngn |
| ---- | --------------- | ---------------- | ------------------ |
| 1.0  | 5459.919        | 248.778          | 137.405            |
| 2.0  | 3764.255        | 213.413          | 128.527            |
| 3.0  | 3866.213        | 198.384          | 131.204            |
| 4.0  | 4028.524        | 194.082          | 131.097            |
| 5.0  | 4257.661        | 190.069          | 151.985            |
| 6.0  | 5103.286        | 213.824          | 192.214            |
| 7.0  | 5340.546        | 248.519          | 207.338            |
| 8.0  | 5182.573        | 221.852          | 174.223            |
| 9.0  | 4957.296        | 236.547          | 164.292            |
| 10.0 | 4632.927        | 276.243          | 154.505            |
| 11.0 | 4751.406        | 275.496          | 159.691            |
| 12.0 | 4982.599        | 268.095          | 170.98             |

## Relationships With Weather and Economic Variables

- Correlations with exchange rate, inflation, fuel, and food-price-index features are meaningful screening signals, but they are not causal proof.
- Several economic variables move strongly over time, so they may correlate with prices because of shared trend rather than direct short-term response.
- Weather features are Port Harcourt-specific and align monthly; their influence should be re-tested after lag and rolling-window feature engineering.

Top absolute Pearson correlations for `maize_price_ngn`:
| feature                                  | correlation |
| ---------------------------------------- | ----------- |
| year                                     | -0.7517     |
| time_idx                                 | -0.7465     |
| pms_petrol_price_ngn_per_litre           | -0.7164     |
| usd_ngn_official_avg_rate                | -0.6969     |
| worldbank_food_price_index               | -0.6784     |
| core_less_farm_produce_inflation_yoy_pct | -0.6565     |
| inflation_12m_avg_pct                    | -0.6132     |
| food_inflation_12m_avg_pct               | -0.5791     |
| inflation_yoy_pct                        | -0.5016     |
| pms_petrol_inflation_yoy_pct             | -0.3844     |

Top absolute Pearson correlations for `onions_price_ngn`:
| feature                                  | correlation |
| ---------------------------------------- | ----------- |
| worldbank_food_price_index               | 0.8968      |
| usd_ngn_official_avg_rate                | 0.8775      |
| pms_petrol_price_ngn_per_litre           | 0.8186      |
| time_idx                                 | 0.7906      |
| food_inflation_12m_avg_pct               | 0.7762      |
| year                                     | 0.7576      |
| core_less_farm_produce_inflation_yoy_pct | 0.7063      |
| inflation_12m_avg_pct                    | 0.6232      |
| inflation_yoy_pct                        | 0.5384      |
| food_inflation_yoy_pct                   | 0.3647      |

Top absolute Pearson correlations for `tomatoes_price_ngn`:
| feature                                  | correlation |
| ---------------------------------------- | ----------- |
| worldbank_food_price_index               | 0.9045      |
| usd_ngn_official_avg_rate                | 0.9014      |
| pms_petrol_price_ngn_per_litre           | 0.8475      |
| time_idx                                 | 0.8227      |
| year                                     | 0.7862      |
| food_inflation_12m_avg_pct               | 0.7469      |
| core_less_farm_produce_inflation_yoy_pct | 0.7253      |
| inflation_12m_avg_pct                    | 0.6268      |
| inflation_yoy_pct                        | 0.5337      |
| food_inflation_yoy_pct                   | 0.3504      |

## Random Forest Diagnostic Feature Importance

A simple Random Forest regression was used only as an EDA diagnostic. It excluded all commodity price columns from the feature matrix to avoid direct target leakage and did not train a forecasting model.

Top Random Forest diagnostic features for `maize_price_ngn`:
| feature                                  | permutation_importance_mean | permutation_importance_std | cv_mae_mean |
| ---------------------------------------- | --------------------------- | -------------------------- | ----------- |
| worldbank_food_price_index               | 684.4076                    | 64.2569                    | 2372.1088   |
| usd_ngn_official_avg_rate                | 528.9545                    | 42.4812                    | 2372.1088   |
| time_idx                                 | 505.8991                    | 48.0117                    | 2372.1088   |
| pms_petrol_price_ngn_per_litre           | 358.5098                    | 35.3843                    | 2372.1088   |
| inflation_12m_avg_pct                    | 289.7152                    | 36.7131                    | 2372.1088   |
| food_inflation_12m_avg_pct               | 277.7656                    | 31.8615                    | 2372.1088   |
| inflation_yoy_pct                        | 143.8174                    | 14.8035                    | 2372.1088   |
| core_less_farm_produce_inflation_yoy_pct | 110.8637                    | 9.9303                     | 2372.1088   |

Top Random Forest diagnostic features for `onions_price_ngn`:
| feature                                      | permutation_importance_mean | permutation_importance_std | cv_mae_mean |
| -------------------------------------------- | --------------------------- | -------------------------- | ----------- |
| worldbank_food_price_index                   | 22.1764                     | 2.9232                     | 89.9035     |
| time_idx                                     | 18.0258                     | 2.9869                     | 89.9035     |
| pms_petrol_price_ngn_per_litre               | 15.3641                     | 2.1798                     | 89.9035     |
| usd_ngn_official_avg_rate                    | 12.8698                     | 1.7624                     | 89.9035     |
| food_inflation_12m_avg_pct                   | 9.6736                      | 0.561                      | 89.9035     |
| core_less_farm_produce_inflation_yoy_pct     | 6.0958                      | 0.3859                     | 89.9035     |
| inflation_yoy_pct                            | 5.2001                      | 0.6665                     | 89.9035     |
| worldbank_food_price_index_inflation_yoy_pct | 4.1528                      | 0.316                      | 89.9035     |

Top Random Forest diagnostic features for `tomatoes_price_ngn`:
| feature                                  | permutation_importance_mean | permutation_importance_std | cv_mae_mean |
| ---------------------------------------- | --------------------------- | -------------------------- | ----------- |
| worldbank_food_price_index               | 12.3413                     | 1.36                       | 59.2929     |
| time_idx                                 | 11.4505                     | 1.305                      | 59.2929     |
| pms_petrol_price_ngn_per_litre           | 9.9184                      | 1.1945                     | 59.2929     |
| usd_ngn_official_avg_rate                | 8.1335                      | 0.7178                     | 59.2929     |
| food_inflation_12m_avg_pct               | 5.4329                      | 0.3343                     | 59.2929     |
| core_less_farm_produce_inflation_yoy_pct | 3.8431                      | 0.3216                     | 59.2929     |
| inflation_yoy_pct                        | 2.6154                      | 0.3112                     | 59.2929     |
| inflation_12m_avg_pct                    | 2.1765                      | 0.4739                     | 59.2929     |

## Anomalies and Outliers

- IQR outlier rows detected: `17`.
|                                              | outlier_count |
| -------------------------------------------- | ------------- |
| pms_petrol_inflation_yoy_pct                 | 7             |
| worldbank_food_price_index_inflation_yoy_pct | 5             |
| inflation_12m_avg_pct                        | 2             |
| usd_ngn_observation_days                     | 2             |
| onions_price_ngn                             | 1             |

Commodity price outliers:
| column           | date       | value             | lower_iqr_bound    | upper_iqr_bound   |
| ---------------- | ---------- | ----------------- | ------------------ | ----------------- |
| onions_price_ngn | 2024-10-15 | 590.8812121212122 | -152.5915981900452 | 588.4369773755656 |

## Recommendations Before Training

- Use time-aware train/validation/test splits; avoid random row splitting.
- Scale all numeric features before Transformer training because feature magnitudes differ sharply.
- Consider reshaping to long format with a commodity identifier if you want one global model across maize, onions, and tomatoes.
- Add lag features, rolling averages, rolling volatility, month-over-month changes, and year-over-year changes.
- Test lagged weather and macro variables; same-month relationships may be weaker than delayed effects.
- Keep the original price values unchanged; review outliers manually before capping because shocks may be useful signals.
- Treat season indicators as approximate. Replace them with observed local planting/harvest calendars if those become available.
- Consider adding market/location identifiers before deployment if forecasts are meant for multiple markets.

## Generated Artifacts

- `01_time_series_commodity_prices.png`
- `02_standardized_price_movements.png`
- `03_monthly_trends.png`
- `04_yearly_trends.png`
- `05_monthly_seasonality_boxplots.png`
- `06_prices_by_harvest_season_indicator.png`
- `06_prices_by_planting_season_indicator.png`
- `06_prices_by_rainy_season_indicator.png`
- `07_feature_correlation_heatmap.png`
- `08_top_target_correlations.png`
- `09_price_distributions.png`
- `10_feature_distributions_1.png`
- `10_feature_distributions_2.png`
- `10_feature_distributions_3.png`
- `11_target_outlier_boxplots.png`
- `12_pairplot_key_features.png`
- `13_rf_importance_maize_price_ngn.png`
- `13_rf_importance_onions_price_ngn.png`
- `13_rf_importance_tomatoes_price_ngn.png`
- `correlation_matrix.csv`
- `data_types.csv`
- `iqr_outliers.csv`
- `missing_values.csv`
- `rf_feature_importance_all_targets.csv`
- `rf_feature_importance_maize_price_ngn.csv`
- `rf_feature_importance_onions_price_ngn.csv`
- `rf_feature_importance_tomatoes_price_ngn.csv`
- `seasonality_summary.csv`
- `summary_statistics.csv`
- `top_correlations_maize_price_ngn.csv`
- `top_correlations_onions_price_ngn.csv`
- `top_correlations_tomatoes_price_ngn.csv`