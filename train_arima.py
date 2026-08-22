import itertools
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


DATA_PATH = Path("arima_dataset.csv")
OUT_DIR = Path("outputs") / "arima"
MODEL_DIR = OUT_DIR / "models"
PLOT_DIR = OUT_DIR / "plots"
PRED_DIR = OUT_DIR / "predictions"
TUNING_DIR = OUT_DIR / "tuning"
METRICS_PATH = OUT_DIR / "arima_metrics.csv"
REPORT_PATH = Path("arima_report.md")

TARGETS = ["maize_price_ngn", "onions_price_ngn", "tomatoes_price_ngn"]

EXOG_SETS = {
    "none": [],
    "calendar": [
        "month_sin",
        "month_cos",
        "rainy_season_indicator",
        "planting_season_indicator",
        "harvest_season_indicator",
    ],
    "macro_food_fuel": [
        "usd_ngn_official_avg_rate",
        "inflation_yoy_pct",
        "food_inflation_yoy_pct",
        "pms_petrol_price_ngn_per_litre",
        "worldbank_food_price_index",
    ],
}

ORDERS = [
    (0, 1, 0),
    (1, 1, 0),
    (0, 1, 1),
    (1, 1, 1),
    (1, 0, 1),
]

SEASONAL_ORDERS = [
    (0, 0, 0, 12),
    (1, 0, 0, 12),
    (0, 1, 0, 12),
]

TRANSFORMS = ["none", "log"]


def ensure_dirs():
    for path in [OUT_DIR, MODEL_DIR, PLOT_DIR, PRED_DIR, TUNING_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - actual
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(np.mean(np.abs(err / actual)) * 100),
    }


def transform_y(y: pd.Series, transform: str) -> pd.Series:
    if transform == "log":
        return np.log(y)
    return y.copy()


def inverse_y(y: np.ndarray | pd.Series, transform: str) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    if transform == "log":
        return np.exp(arr)
    return arr


def fit_exog_scaler(train_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        mean = float(train_df[col].mean())
        std = float(train_df[col].std(ddof=0))
        if not np.isfinite(std) or std == 0:
            std = 1.0
        rows.append({"column": col, "mean": mean, "std": std})
    return pd.DataFrame(rows)


def scale_exog(df: pd.DataFrame, scaler: pd.DataFrame, cols: list[str]) -> pd.DataFrame | None:
    if not cols:
        return None
    params = scaler.set_index("column")
    out = pd.DataFrame(index=df.index)
    for col in cols:
        out[col] = (df[col] - params.loc[col, "mean"]) / params.loc[col, "std"]
    return out


def markdown_table(df: pd.DataFrame, index: bool = False) -> str:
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


def build_model(y: pd.Series, exog: pd.DataFrame | None, order: tuple, seasonal_order: tuple):
    return SARIMAX(
        y,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False,
        concentrate_scale=True,
    )


def fit_candidate(y_train, exog_train, order, seasonal_order):
    model = build_model(y_train, exog_train, order, seasonal_order)
    return model.fit(disp=False, maxiter=60, method="lbfgs", cov_type="none")


def forecast_result(result, steps: int, exog_future: pd.DataFrame | None, transform: str) -> np.ndarray:
    forecast = result.get_forecast(steps=steps, exog=exog_future).predicted_mean
    pred = inverse_y(forecast, transform)
    return np.clip(pred, a_min=0, a_max=None)


def tune_target(df: pd.DataFrame, target: str) -> tuple[dict, pd.DataFrame]:
    train = df[df["split"].eq("train")].copy()
    val = df[df["split"].eq("validation")].copy()
    records = []

    y_val_actual = val[target].to_numpy(dtype=float)
    best = None

    for transform, exog_name, order, seasonal_order in itertools.product(
        TRANSFORMS, EXOG_SETS.keys(), ORDERS, SEASONAL_ORDERS
    ):
        exog_cols = EXOG_SETS[exog_name]
        try:
            y_train = transform_y(train[target], transform)
            scaler = fit_exog_scaler(train, exog_cols)
            exog_train = scale_exog(train, scaler, exog_cols)
            exog_val = scale_exog(val, scaler, exog_cols)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = fit_candidate(y_train, exog_train, order, seasonal_order)
                pred = forecast_result(result, len(val), exog_val, transform)
            score = metrics(y_val_actual, pred)
            record = {
                "target": target,
                "transform": transform,
                "exog_set": exog_name,
                "order": str(order),
                "seasonal_order": str(seasonal_order),
                "aic": float(result.aic) if np.isfinite(result.aic) else np.nan,
                "bic": float(result.bic) if np.isfinite(result.bic) else np.nan,
                "validation_MAE": score["MAE"],
                "validation_RMSE": score["RMSE"],
                "validation_MAPE": score["MAPE"],
                "status": "ok",
            }
            records.append(record)
            if best is None or (score["RMSE"], score["MAE"]) < (best["validation_RMSE"], best["validation_MAE"]):
                best = record.copy()
        except Exception as exc:
            records.append(
                {
                    "target": target,
                    "transform": transform,
                    "exog_set": exog_name,
                    "order": str(order),
                    "seasonal_order": str(seasonal_order),
                    "aic": np.nan,
                    "bic": np.nan,
                    "validation_MAE": np.nan,
                    "validation_RMSE": np.nan,
                    "validation_MAPE": np.nan,
                    "status": f"failed: {type(exc).__name__}",
                }
            )

    tuning = pd.DataFrame(records)
    if best is None:
        raise RuntimeError(f"No valid SARIMAX candidate for {target}")
    return best, tuning


def parse_tuple(text: str) -> tuple:
    return tuple(int(x.strip()) for x in text.strip("()").split(","))


def final_fit_and_forecast(df: pd.DataFrame, target: str, best: dict) -> tuple[object, pd.DataFrame, pd.DataFrame]:
    train_val = df[df["split"].isin(["train", "validation"])].copy()
    test = df[df["split"].eq("test")].copy()
    exog_cols = EXOG_SETS[best["exog_set"]]
    order = parse_tuple(best["order"])
    seasonal_order = parse_tuple(best["seasonal_order"])
    transform = best["transform"]

    y_train_val = transform_y(train_val[target], transform)
    scaler = fit_exog_scaler(train_val, exog_cols)
    exog_train_val = scale_exog(train_val, scaler, exog_cols)
    exog_test = scale_exog(test, scaler, exog_cols)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit_candidate(y_train_val, exog_train_val, order, seasonal_order)
        pred = forecast_result(result, len(test), exog_test, transform)

    pred_df = pd.DataFrame(
        {
            "date": test["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            "split": "test",
            "commodity": target.replace("_price_ngn", ""),
            "target_column": target,
            "actual": test[target].to_numpy(dtype=float),
            "predicted": pred,
        }
    )
    pred_df["error"] = pred_df["predicted"] - pred_df["actual"]
    pred_df["absolute_error"] = pred_df["error"].abs()
    pred_df["absolute_percentage_error"] = pred_df["absolute_error"] / pred_df["actual"] * 100

    scaler["target"] = target
    scaler["exog_set"] = best["exog_set"]
    return result, pred_df, scaler


def plot_predictions(pred_df: pd.DataFrame, target: str):
    commodity = target.replace("_price_ngn", "")
    plt.figure(figsize=(10, 5))
    dates = pd.to_datetime(pred_df["date"])
    plt.plot(dates, pred_df["actual"], marker="o", linewidth=2, label="Actual")
    plt.plot(dates, pred_df["predicted"], marker="o", linewidth=2, label="Predicted")
    plt.title(f"ARIMA/SARIMA Test Forecast: {commodity.title()}")
    plt.xlabel("Date")
    plt.ylabel("Price (NGN)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / f"{commodity}_actual_vs_predicted.png", dpi=180, bbox_inches="tight")
    plt.close()


def write_report(metrics_df: pd.DataFrame, chosen_df: pd.DataFrame, tuning_summary: pd.DataFrame):
    report = []
    report.append("# ARIMA/SARIMA Training Report\n")
    report.append("## Dataset and Split\n")
    report.append("- Source dataset: `arima_dataset.csv`.")
    report.append("- Existing chronological split was used exactly as prepared.")
    report.append("- Train: `2022-02-15` to `2024-12-15`.")
    report.append("- Validation: `2025-01-15` to `2025-08-15`.")
    report.append("- Test: `2025-09-15` to `2026-04-15`.")
    report.append("- Parameter tuning used the validation split only. Final test forecasts were produced after refitting each chosen model on train + validation.\n")

    report.append("## Modeling Approach\n")
    report.append("- Used `statsmodels` SARIMAX, which supports ARIMA, seasonal ARIMA, and optional exogenous regressors.")
    report.append("- Tuned non-seasonal `(p,d,q)`, seasonal `(P,D,Q,12)`, log/no-log target transformation, and compact exogenous feature sets.")
    report.append("- Candidate exogenous sets were intentionally compact because the dataset has only 35 training rows and 8 validation rows.")
    report.append("- Engineered target lag columns were not used as SARIMAX exogenous regressors; SARIMAX models target history internally, and adding many target-derived regressors would be unstable on this small dataset.\n")

    report.append("## Chosen Parameters\n")
    report.append(markdown_table(chosen_df, index=False))
    report.append("\n## Test Performance\n")
    report.append(markdown_table(metrics_df, index=False))
    report.append("\n## Validation Search Summary\n")
    report.append(markdown_table(tuning_summary, index=False))

    report.append("\n## Strengths\n")
    report.append("- Chronological splits prevent random-split leakage.")
    report.append("- Validation-based parameter selection keeps the test split untouched until final evaluation.")
    report.append("- Seasonal monthly orders allow the model to test yearly seasonality.")
    report.append("- Optional log transformation helps stabilize variance and keep forecasts positive after inversion.")
    report.append("- Compact exogenous sets reduce overfitting risk relative to using all 100+ engineered columns.\n")

    report.append("## Weaknesses\n")
    report.append("- The usable model-ready sample is small: 35 train, 8 validation, and 8 test observations.")
    report.append("- Monthly SARIMA with period 12 has limited seasonal history available, so seasonal parameters may be fragile.")
    report.append("- Exogenous variables for the test period are observed values from the prepared dataset; for real future deployment, those covariates must be forecast or replaced by known calendar features.")
    report.append("- ARIMA/SARIMA is linear and may miss nonlinear interactions captured by LSTM/Informer models.")
    report.append("- 2026 test coverage is only January-April, so test metrics reflect a short horizon.\n")

    report.append("## Saved Artifacts\n")
    report.append("- Trained models: `outputs/arima/models/*_sarimax_results.pkl`.")
    report.append("- Model summaries: `outputs/arima/models/*_model_summary.txt`.")
    report.append("- Predictions: `outputs/arima/predictions/arima_test_predictions.csv` and per-commodity CSVs.")
    report.append("- Metrics: `outputs/arima/arima_metrics.csv`.")
    report.append("- Tuning logs: `outputs/arima/tuning/*_validation_grid.csv`.")
    report.append("- Actual vs predicted plots: `outputs/arima/plots/*_actual_vs_predicted.png`.")

    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")


def main():
    ensure_dirs()
    df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    df.index = df["date"].dt.to_period("M")

    all_predictions = []
    all_metrics = []
    chosen_rows = []
    tuning_rows = []
    scaler_rows = []

    for target in TARGETS:
        print(f"Tuning {target}...")
        best, tuning = tune_target(df, target)
        tuning.to_csv(TUNING_DIR / f"{target}_validation_grid.csv", index=False)
        tuning_ok = tuning[tuning["status"].eq("ok")].copy()
        tuning_rows.append(
            {
                "target": target,
                "valid_candidates": int(len(tuning_ok)),
                "failed_candidates": int(len(tuning) - len(tuning_ok)),
                "best_validation_RMSE": best["validation_RMSE"],
                "best_validation_MAE": best["validation_MAE"],
                "best_validation_MAPE": best["validation_MAPE"],
            }
        )

        print(f"Best for {target}: {best}")
        result, pred_df, scaler_df = final_fit_and_forecast(df, target, best)
        commodity = target.replace("_price_ngn", "")
        result.save(MODEL_DIR / f"{commodity}_sarimax_results.pkl")
        (MODEL_DIR / f"{commodity}_model_summary.txt").write_text(str(result.summary()), encoding="utf-8")
        pred_df.to_csv(PRED_DIR / f"{commodity}_test_predictions.csv", index=False)
        plot_predictions(pred_df, target)

        score = metrics(pred_df["actual"], pred_df["predicted"])
        score_row = {
            "commodity": commodity,
            "target_column": target,
            "MAE": score["MAE"],
            "RMSE": score["RMSE"],
            "MAPE": score["MAPE"],
            "test_start": pred_df["date"].min(),
            "test_end": pred_df["date"].max(),
            "test_rows": len(pred_df),
        }
        all_metrics.append(score_row)
        all_predictions.append(pred_df)

        chosen = {
            "commodity": commodity,
            "target_column": target,
            "order": best["order"],
            "seasonal_order": best["seasonal_order"],
            "transform": best["transform"],
            "exog_set": best["exog_set"],
            "exog_columns": ", ".join(EXOG_SETS[best["exog_set"]]) if EXOG_SETS[best["exog_set"]] else "none",
            "validation_MAE": best["validation_MAE"],
            "validation_RMSE": best["validation_RMSE"],
            "validation_MAPE": best["validation_MAPE"],
            "final_aic": float(result.aic) if np.isfinite(result.aic) else np.nan,
            "final_bic": float(result.bic) if np.isfinite(result.bic) else np.nan,
        }
        chosen_rows.append(chosen)
        scaler_rows.append(scaler_df)

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(PRED_DIR / "arima_test_predictions.csv", index=False)

    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(METRICS_PATH, index=False)

    chosen_df = pd.DataFrame(chosen_rows)
    chosen_df.to_csv(OUT_DIR / "chosen_model_parameters.csv", index=False)

    tuning_summary = pd.DataFrame(tuning_rows)
    tuning_summary.to_csv(OUT_DIR / "validation_tuning_summary.csv", index=False)

    if scaler_rows:
        pd.concat(scaler_rows, ignore_index=True).to_csv(OUT_DIR / "exog_scaling_parameters.csv", index=False)

    write_report(metrics_df, chosen_df, tuning_summary)

    validation = {
        "prediction_rows": int(len(predictions)),
        "metrics_rows": int(len(metrics_df)),
        "missing_predictions": int(predictions.isna().sum().sum()),
        "nonfinite_predictions": int(np.isinf(predictions.select_dtypes(include=[np.number]).to_numpy()).sum()),
        "models_saved": int(len(list(MODEL_DIR.glob("*_sarimax_results.pkl")))),
        "plots_saved": int(len(list(PLOT_DIR.glob("*_actual_vs_predicted.png")))),
    }
    (OUT_DIR / "arima_validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")

    print("ARIMA/SARIMA training complete.")
    print(metrics_df.to_string(index=False))
    print(validation)


if __name__ == "__main__":
    main()
