from pathlib import Path

import numpy as np
import pandas as pd


SOURCE = Path("enhanced_farm_prices_dataset.csv")
ARIMA_OUT = Path("arima_dataset.csv")
LSTM_OUT = Path("lstm_dataset.csv")
INFORMER_OUT = Path("informer_dataset.csv")
REPORT_OUT = Path("feature_engineering_report.md")
ARTIFACT_DIR = Path("outputs") / "feature_engineering"

TARGETS = ["maize_price_ngn", "onions_price_ngn", "tomatoes_price_ngn"]

BASE_TIME_COLS = [
    "year",
    "month",
    "time_idx",
    "month_sin",
    "month_cos",
    "rainy_season_indicator",
    "planting_season_indicator",
    "harvest_season_indicator",
]

EXOG_COLS = [
    "avg_temperature_c",
    "rainfall_mm",
    "relative_humidity_pct",
    "inflation_yoy_pct",
    "inflation_12m_avg_pct",
    "food_inflation_yoy_pct",
    "food_inflation_12m_avg_pct",
    "core_less_farm_produce_inflation_yoy_pct",
    "usd_ngn_official_avg_rate",
    "usd_ngn_observation_days",
    "pms_petrol_price_ngn_per_litre",
    "pms_petrol_inflation_yoy_pct",
    "pms_petrol_price_trust_score",
    "worldbank_food_price_index",
    "worldbank_food_price_index_inflation_yoy_pct",
    "worldbank_food_price_index_trust_score",
]

KEY_EXOG_FOR_LAGS = [
    "avg_temperature_c",
    "rainfall_mm",
    "relative_humidity_pct",
    "inflation_yoy_pct",
    "food_inflation_yoy_pct",
    "usd_ngn_official_avg_rate",
    "pms_petrol_price_ngn_per_litre",
    "worldbank_food_price_index",
]

TARGET_LAGS = [1, 2, 3, 6, 12]
ROLLING_WINDOWS = [3, 6, 12]
PCT_CHANGE_PERIODS = [1, 3, 12]
MOMENTUM_WINDOWS = [3, 6]
EXOG_LAGS = [1, 3]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["quarter"] = out["date"].dt.quarter.astype(int)
    out["quarter_sin"] = np.sin(2 * np.pi * out["quarter"] / 4).round(8)
    out["quarter_cos"] = np.cos(2 * np.pi * out["quarter"] / 4).round(8)
    out["is_start_of_year"] = out["month"].eq(1).astype(int)
    out["is_end_of_year"] = out["month"].eq(12).astype(int)
    return out


def add_target_history_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    out = df.copy()
    records = []
    for target in TARGETS:
        for lag in TARGET_LAGS:
            col = f"{target}_lag_{lag}"
            out[col] = out[target].shift(lag)
            records.append(
                {
                    "feature": col,
                    "type": "target_lag",
                    "source": target,
                    "lookback_months": lag,
                    "description": f"{lag}-month lag of {target}; gives the model recent price memory without using current/future target values.",
                }
            )

        shifted = out[target].shift(1)
        for window in ROLLING_WINDOWS:
            mean_col = f"{target}_rolling_mean_{window}"
            std_col = f"{target}_rolling_std_{window}"
            out[mean_col] = shifted.rolling(window=window, min_periods=window).mean()
            out[std_col] = shifted.rolling(window=window, min_periods=window).std(ddof=0)
            records.append(
                {
                    "feature": mean_col,
                    "type": "target_rolling_mean",
                    "source": target,
                    "lookback_months": window,
                    "description": f"Mean of the previous {window} monthly {target} values; smooths short-term noise and captures local trend.",
                }
            )
            records.append(
                {
                    "feature": std_col,
                    "type": "target_rolling_std",
                    "source": target,
                    "lookback_months": window,
                    "description": f"Standard deviation of the previous {window} monthly {target} values; captures recent volatility.",
                }
            )

        for period in PCT_CHANGE_PERIODS:
            col = f"{target}_pct_change_{period}m_lagged_pct"
            out[col] = out[target].shift(1).pct_change(periods=period) * 100
            records.append(
                {
                    "feature": col,
                    "type": "target_pct_change",
                    "source": target,
                    "lookback_months": period + 1,
                    "description": f"Lagged {period}-month percentage change for {target}; measures prior acceleration without using the current target.",
                }
            )

        for window in MOMENTUM_WINDOWS:
            col = f"{target}_momentum_{window}m"
            out[col] = out[target].shift(1) - out[target].shift(window + 1)
            records.append(
                {
                    "feature": col,
                    "type": "target_momentum",
                    "source": target,
                    "lookback_months": window + 1,
                    "description": f"Difference between last month's {target} and its value {window + 1} months back; captures recent directional momentum.",
                }
            )
    return out, records


def add_exogenous_history_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    out = df.copy()
    records = []
    for col in KEY_EXOG_FOR_LAGS:
        for lag in EXOG_LAGS:
            feature = f"{col}_lag_{lag}"
            out[feature] = out[col].shift(lag)
            records.append(
                {
                    "feature": feature,
                    "type": "exogenous_lag",
                    "source": col,
                    "lookback_months": lag,
                    "description": f"{lag}-month lag of {col}; useful when future same-month exogenous values are unavailable at forecast time.",
                }
            )
        roll_col = f"{col}_rolling_mean_3"
        out[roll_col] = out[col].shift(1).rolling(window=3, min_periods=3).mean()
        records.append(
            {
                "feature": roll_col,
                "type": "exogenous_rolling_mean",
                "source": col,
                "lookback_months": 3,
                "description": f"Mean of the previous 3 monthly {col} values; smooths noisy external covariates.",
            }
        )
    return out, records


def assign_splits(df: pd.DataFrame) -> pd.Series:
    n = len(df)
    train_end = int(np.floor(n * 0.70))
    val_end = int(np.floor(n * 0.85))
    split = pd.Series("test", index=df.index)
    split.iloc[:train_end] = "train"
    split.iloc[train_end:val_end] = "validation"
    return split


def fit_train_scalers(df: pd.DataFrame, cols: list[str], split_col: str = "split") -> pd.DataFrame:
    train = df[df[split_col].eq("train")]
    rows = []
    for col in cols:
        mean = float(train[col].mean())
        std = float(train[col].std(ddof=0))
        if std == 0 or np.isnan(std):
            std = 1.0
        rows.append({"column": col, "mean_train": mean, "std_train": std})
    return pd.DataFrame(rows)


def apply_scalers(df: pd.DataFrame, scaler_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    params = scaler_df.set_index("column")
    for col in cols:
        out[f"scaled_{col}"] = (out[col] - params.loc[col, "mean_train"]) / params.loc[col, "std_train"]
    return out


def markdown_table(df: pd.DataFrame, index: bool = True) -> str:
    table = df.copy()
    if index:
        table = table.reset_index()
        table.columns = [""] + [str(c) for c in table.columns[1:]]
    else:
        table.columns = [str(c) for c in table.columns]
    rows = [list(map(str, table.columns))]
    for _, row in table.iterrows():
        rows.append(["" if pd.isna(v) else str(v) for v in row.tolist()])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    header = "| " + " | ".join(rows[0][i].ljust(widths[i]) for i in range(len(widths))) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    body = ["| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(widths))) + " |" for row in rows[1:]]
    return "\n".join([header, sep] + body)


def make_informer_long_dataset(wide_raw: pd.DataFrame, scaler_df: pd.DataFrame, shared_scaled_cols: list[str]) -> pd.DataFrame:
    params = scaler_df.set_index("column")
    rows = []
    commodity_map = {
        "maize_price_ngn": {"commodity": "maize", "commodity_id": 0},
        "onions_price_ngn": {"commodity": "onions", "commodity_id": 1},
        "tomatoes_price_ngn": {"commodity": "tomatoes", "commodity_id": 2},
    }
    common_cols = [
        "date",
        "split",
        "year",
        "month",
        "quarter",
        "time_idx",
        "month_sin",
        "month_cos",
        "quarter_sin",
        "quarter_cos",
        "rainy_season_indicator",
        "planting_season_indicator",
        "harvest_season_indicator",
        "is_start_of_year",
        "is_end_of_year",
    ]
    scaled_common_cols = [f"scaled_{col}" for col in shared_scaled_cols if f"scaled_{col}" in wide_raw.columns]
    generic_history_suffixes = []
    for lag in TARGET_LAGS:
        generic_history_suffixes.append((f"_lag_{lag}", f"target_lag_{lag}"))
    for window in ROLLING_WINDOWS:
        generic_history_suffixes.append((f"_rolling_mean_{window}", f"target_rolling_mean_{window}"))
        generic_history_suffixes.append((f"_rolling_std_{window}", f"target_rolling_std_{window}"))
    for period in PCT_CHANGE_PERIODS:
        generic_history_suffixes.append((f"_pct_change_{period}m_lagged_pct", f"target_pct_change_{period}m_lagged_pct"))
    for window in MOMENTUM_WINDOWS:
        generic_history_suffixes.append((f"_momentum_{window}m", f"target_momentum_{window}m"))

    for _, row in wide_raw.iterrows():
        base = {col: row[col] for col in common_cols}
        for col in scaled_common_cols:
            base[col] = row[col]
        for target, meta in commodity_map.items():
            out = dict(base)
            out["commodity"] = meta["commodity"]
            out["commodity_id"] = meta["commodity_id"]
            out["target_price_ngn"] = row[target]
            out["target_price_scaled"] = (row[target] - params.loc[target, "mean_train"]) / params.loc[target, "std_train"]
            for suffix, generic_name in generic_history_suffixes:
                raw_col = f"{target}{suffix}"
                scaled_col = f"scaled_{raw_col}"
                out[generic_name] = row[raw_col]
                out[f"scaled_{generic_name}"] = row[scaled_col]
            rows.append(out)
    long_df = pd.DataFrame(rows)
    sort_cols = ["date", "commodity_id"]
    return long_df.sort_values(sort_cols).reset_index(drop=True)


def write_markdown_report(
    source_df: pd.DataFrame,
    engineered_df: pd.DataFrame,
    arima_df: pd.DataFrame,
    lstm_df: pd.DataFrame,
    informer_df: pd.DataFrame,
    feature_records: list[dict],
    scale_cols: list[str],
    scaler_df: pd.DataFrame,
):
    split_summary = engineered_df.groupby("split").agg(
        rows=("date", "count"),
        start_date=("date", "min"),
        end_date=("date", "max"),
    )
    split_summary["start_date"] = split_summary["start_date"].dt.strftime("%Y-%m-%d")
    split_summary["end_date"] = split_summary["end_date"].dt.strftime("%Y-%m-%d")

    feature_df = pd.DataFrame(feature_records)
    type_counts = feature_df["type"].value_counts().rename_axis("feature_type").reset_index(name="count")

    report = []
    report.append("# Feature Engineering Report\n")
    report.append("## Source Feature Review\n")
    report.append(f"- Source dataset: `{SOURCE}`")
    report.append(f"- Source shape: `{source_df.shape[0]}` rows x `{source_df.shape[1]}` columns")
    report.append(f"- Source date range: `{source_df['date'].min().date()}` to `{source_df['date'].max().date()}`")
    report.append("- Existing target columns: `maize_price_ngn`, `onions_price_ngn`, `tomatoes_price_ngn`.")
    report.append("- Existing calendar features: `year`, `month`, `time_idx`, `month_sin`, `month_cos`, rainy/planting/harvest season indicators.")
    report.append("- Existing external features: Port Harcourt weather, CBN inflation, CBN official USD/NGN rate, PMS petrol price, and World Bank food price index features.\n")

    report.append("## Additional Features Needed\n")
    report.append("The enriched dataset already had external covariates, but it lacked explicit history-aware features needed by many forecasting workflows. I added lag, rolling, percentage-change, and momentum features using only information available before the prediction month. I also added quarterly cyclical encodings and start/end-of-year flags.\n")

    report.append("## Engineered Feature Families\n")
    report.append(markdown_table(type_counts, index=False))
    report.append("\n### Target History Features\n")
    report.append(f"- Lags: `{TARGET_LAGS}` months for each target.")
    report.append(f"- Rolling means/stds: shifted rolling windows `{ROLLING_WINDOWS}` months for each target.")
    report.append(f"- Lagged percentage changes: `{PCT_CHANGE_PERIODS}` months for each target.")
    report.append(f"- Momentum: previous-month value minus value `{MOMENTUM_WINDOWS}` months earlier.\n")
    report.append("These features help models capture autoregressive memory, trend smoothing, volatility, acceleration, and short-term directional changes.\n")

    report.append("### Exogenous History Features\n")
    report.append(f"- Key exogenous columns lagged by `{EXOG_LAGS}` months and smoothed with 3-month shifted rolling means.")
    report.append("- This is useful because future weather, inflation, exchange-rate, fuel, and food-index values may not be known at forecast time unless supplied by another forecast or scenario.\n")

    report.append("### Calendar and Seasonal Encoding\n")
    report.append("- Existing `month_sin` and `month_cos` were retained because they encode seasonality without an artificial December-January discontinuity.")
    report.append("- Added `quarter`, `quarter_sin`, `quarter_cos`, `is_start_of_year`, and `is_end_of_year` to capture quarterly and boundary effects.\n")

    report.append("## Leakage Controls\n")
    report.append("- All target lag, rolling, percentage-change, and momentum features are shifted so they do not use the current target value as an input feature.")
    report.append("- Chronological splits were assigned after feature creation and missing lookback rows were removed.")
    report.append("- Neural normalization parameters were fitted on the training split only, then applied to validation/test rows.")
    report.append("- ARIMA data was intentionally left unscaled because ARIMA/SARIMAX models generally operate on the original scale and handle differencing internally.\n")

    report.append("## Dropped Rows\n")
    report.append("- The initial warm-up rows were removed because long lookback features are unavailable at the beginning of the series.")
    report.append("- The most demanding feature is lagged 12-month percentage change, which requires both `t-1` and `t-13`; this makes `2022-02-15` the first fully usable row.")
    report.append(f"- Model-ready date range: `{engineered_df['date'].min().date()}` to `{engineered_df['date'].max().date()}`.\n")

    report.append("## Chronological Split\n")
    report.append(markdown_table(split_summary))
    report.append("\nThe split is approximately 70/15/15 after the 12-month lookback warm-up. No random splitting was used.\n")

    report.append("## Output Datasets\n")
    report.append(f"- `arima_dataset.csv`: `{arima_df.shape[0]}` rows x `{arima_df.shape[1]}` columns. Unscaled wide dataset with raw targets, exogenous variables, and engineered history features for ARIMA/SARIMAX-style workflows.")
    report.append(f"- `lstm_dataset.csv`: `{lstm_df.shape[0]}` rows x `{lstm_df.shape[1]}` columns. Wide chronological dataset with raw targets plus train-only z-score scaled continuous features for sliding-window LSTM preparation.")
    report.append(f"- `informer_dataset.csv`: `{informer_df.shape[0]}` rows x `{informer_df.shape[1]}` columns. Long panel dataset with one row per date/commodity, commodity IDs, generic target-history columns, shared covariates, and scaled target values for Informer-style global sequence modeling.\n")

    report.append("## Scaling\n")
    report.append(f"- Scaled continuous columns count: `{len(scale_cols)}`.")
    report.append("- Scaling formula: `(value - training_mean) / training_std`.")
    report.append("- Scaling parameters saved to `outputs/feature_engineering/scaling_parameters.csv`.")
    report.append("- Binary indicators and cyclical sin/cos encodings were not rescaled because they are already bounded/interpretable.\n")

    report.append("## Feature Detail\n")
    detail = feature_df[["feature", "type", "source", "lookback_months", "description"]].copy()
    report.append(markdown_table(detail, index=False))

    report.append("\n## Recommendations Before Model Training\n")
    report.append("- Build sliding windows chronologically; do not shuffle before constructing sequences.")
    report.append("- For validation/test windows, allow historical context from previous splits only as past context, not as labels for training.")
    report.append("- Decide forecast horizon before final supervised target construction, for example 1-month-ahead or multi-step 3/6/12-month forecasting.")
    report.append("- If using future exogenous variables, either supply real forecasts/scenarios or restrict future inputs to known calendar features and lagged observed covariates.")
    report.append("- Consider target-specific scaling or log transforms if model residuals remain heteroscedastic, especially for maize because its scale differs greatly from onions and tomatoes.")
    report.append("- Keep `arima_dataset.csv` unscaled; use differencing and seasonal order selection during ARIMA modeling rather than pre-normalizing.")
    report.append("- Review the 2026 test segment carefully because it covers only January-April.")

    REPORT_OUT.write_text("\n".join(report), encoding="utf-8")


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    source_df = pd.read_csv(SOURCE, parse_dates=["date"]).sort_values("date").reset_index(drop=True)

    df = add_calendar_features(source_df)
    df, target_records = add_target_history_features(df)
    df, exog_records = add_exogenous_history_features(df)
    feature_records = target_records + exog_records

    history_cols = [record["feature"] for record in feature_records]
    required_cols = history_cols + TARGETS + BASE_TIME_COLS + EXOG_COLS + [
        "quarter",
        "quarter_sin",
        "quarter_cos",
        "is_start_of_year",
        "is_end_of_year",
    ]
    engineered = df.dropna(subset=required_cols).copy().reset_index(drop=True)
    engineered["split"] = assign_splits(engineered)

    id_cols = ["date", "split"]
    raw_feature_cols = [
        col
        for col in engineered.columns
        if col not in id_cols
    ]
    arima_df = engineered[id_cols + raw_feature_cols].copy()
    arima_df["date"] = arima_df["date"].dt.strftime("%Y-%m-%d")
    arima_df.to_csv(ARIMA_OUT, index=False)

    binary_cols = [
        "rainy_season_indicator",
        "planting_season_indicator",
        "harvest_season_indicator",
        "is_start_of_year",
        "is_end_of_year",
    ]
    cyclical_cols = ["month_sin", "month_cos", "quarter_sin", "quarter_cos"]
    nominal_time_cols = ["year", "month", "quarter"]
    no_scale_cols = set(binary_cols + cyclical_cols + nominal_time_cols)
    numeric_cols = engineered.select_dtypes(include=[np.number]).columns.tolist()
    constant_or_metadata_cols = {
        "pms_petrol_price_trust_score",
        "worldbank_food_price_index_trust_score",
    }
    scale_cols = [
        col
        for col in numeric_cols
        if col not in no_scale_cols and col not in constant_or_metadata_cols
    ]
    scaler_df = fit_train_scalers(engineered, scale_cols)
    scaler_df.to_csv(ARTIFACT_DIR / "scaling_parameters.csv", index=False)

    scaled_wide = apply_scalers(engineered, scaler_df, scale_cols)
    keep_unscaled_cols = id_cols + TARGETS + binary_cols + cyclical_cols + nominal_time_cols
    scaled_cols = [f"scaled_{col}" for col in scale_cols]
    lstm_df = scaled_wide[keep_unscaled_cols + scaled_cols].copy()
    lstm_df["date"] = lstm_df["date"].dt.strftime("%Y-%m-%d")
    lstm_df.to_csv(LSTM_OUT, index=False)

    shared_scaled_cols = [
        col
        for col in scale_cols
        if not any(col.startswith(f"{target}_") or col == target for target in TARGETS)
    ]
    informer_wide = scaled_wide.copy()
    informer_df = make_informer_long_dataset(informer_wide, scaler_df, shared_scaled_cols)
    informer_df["date"] = pd.to_datetime(informer_df["date"]).dt.strftime("%Y-%m-%d")
    informer_df.to_csv(INFORMER_OUT, index=False)

    pd.DataFrame(feature_records).to_csv(ARTIFACT_DIR / "engineered_feature_inventory.csv", index=False)
    split_summary = engineered.groupby("split").agg(
        rows=("date", "count"),
        start_date=("date", "min"),
        end_date=("date", "max"),
    )
    split_summary.to_csv(ARTIFACT_DIR / "split_summary.csv")

    write_markdown_report(
        source_df=source_df,
        engineered_df=engineered,
        arima_df=arima_df,
        lstm_df=lstm_df,
        informer_df=informer_df,
        feature_records=feature_records,
        scale_cols=scale_cols,
        scaler_df=scaler_df,
    )

    validations = {
        "arima_rows": arima_df.shape[0],
        "arima_cols": arima_df.shape[1],
        "lstm_rows": lstm_df.shape[0],
        "lstm_cols": lstm_df.shape[1],
        "informer_rows": informer_df.shape[0],
        "informer_cols": informer_df.shape[1],
        "engineered_date_min": engineered["date"].min().strftime("%Y-%m-%d"),
        "engineered_date_max": engineered["date"].max().strftime("%Y-%m-%d"),
        "duplicate_dates_arima": int(arima_df["date"].duplicated().sum()),
        "duplicate_date_commodity_informer": int(informer_df.duplicated(["date", "commodity"]).sum()),
        "missing_arima": int(arima_df.isna().sum().sum()),
        "missing_lstm": int(lstm_df.isna().sum().sum()),
        "missing_informer": int(informer_df.isna().sum().sum()),
        "nonfinite_arima": int(np.isinf(arima_df.select_dtypes(include=[np.number]).to_numpy()).sum()),
        "nonfinite_lstm": int(np.isinf(lstm_df.select_dtypes(include=[np.number]).to_numpy()).sum()),
        "nonfinite_informer": int(np.isinf(informer_df.select_dtypes(include=[np.number]).to_numpy()).sum()),
    }
    pd.Series(validations).to_csv(ARTIFACT_DIR / "validation_summary.csv", header=["value"])

    print("Feature engineering complete.")
    for path in [ARIMA_OUT, LSTM_OUT, INFORMER_OUT, REPORT_OUT]:
        print(f"{path} | {path.stat().st_size} bytes")
    print(validations)


if __name__ == "__main__":
    main()
