from pathlib import Path

import numpy as np
import pandas as pd
from django.conf import settings
from rest_framework.exceptions import APIException, ValidationError
from statsmodels.tsa.statespace.sarimax import SARIMAXResults


PROJECT_ROOT = settings.BASE_DIR.parent
ARIMA_MODEL_DIR = PROJECT_ROOT / "outputs" / "arima" / "models"
ARIMA_METRICS_PATH = PROJECT_ROOT / "outputs" / "arima" / "arima_metrics.csv"
CHOSEN_PARAMS_PATH = PROJECT_ROOT / "outputs" / "arima" / "chosen_model_parameters.csv"
EXOG_SCALER_PATH = PROJECT_ROOT / "outputs" / "arima" / "exog_scaling_parameters.csv"
SOURCE_DATA_PATH = PROJECT_ROOT / "enhanced_farm_prices_dataset.csv"

COMMODITY_TARGETS = {
    "maize": "maize_price_ngn",
    "onions": "onions_price_ngn",
    "tomatoes": "tomatoes_price_ngn",
}

ARIMA_EXOG_SETS = {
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


class ModelFileMissing(APIException):
    status_code = 503
    default_detail = "Required trained model artifact is missing."
    default_code = "model_file_missing"


def _future_dates(horizon: int):
    if not SOURCE_DATA_PATH.exists():
        raise APIException("Historical source dataset is missing.")
    df = pd.read_csv(SOURCE_DATA_PATH, parse_dates=["date"])
    last_date = df["date"].max()
    return [last_date + pd.DateOffset(months=i) for i in range(1, horizon + 1)]


def _calendar_frame(dates):
    months = np.array([d.month for d in dates], dtype=float)
    return pd.DataFrame(
        {
            "month_sin": np.sin(2 * np.pi * months / 12),
            "month_cos": np.cos(2 * np.pi * months / 12),
            "rainy_season_indicator": [1 if d.month in [4, 5, 6, 7, 8, 9, 10] else 0 for d in dates],
            "planting_season_indicator": [1 if d.month in [3, 4, 9] else 0 for d in dates],
            "harvest_season_indicator": [1 if d.month in [1, 6, 7, 8, 12] else 0 for d in dates],
        }
    )


def _scale_exog(df: pd.DataFrame, scaler: pd.DataFrame, cols: list[str]) -> pd.DataFrame | None:
    if not cols:
        return None
    params = scaler.set_index("column")
    out = pd.DataFrame(index=df.index)
    for col in cols:
        if col not in df.columns:
            raise ValidationError(f"Future exogenous value unavailable for required column '{col}'.")
        if col not in params.index:
            raise ValidationError(f"Scaling parameter unavailable for exogenous column '{col}'.")
        out[col] = (df[col] - params.loc[col, "mean"]) / params.loc[col, "std"]
    return out


def _load_metric(commodity: str):
    if not ARIMA_METRICS_PATH.exists():
        return {"MAE": None, "RMSE": None, "MAPE": None}
    metrics = pd.read_csv(ARIMA_METRICS_PATH)
    row = metrics[metrics["commodity"].str.lower().eq(commodity)].iloc[0]
    return {"MAE": float(row["MAE"]), "RMSE": float(row["RMSE"]), "MAPE": float(row["MAPE"])}


def forecast_arima(commodity: str, horizon: int):
    if commodity not in COMMODITY_TARGETS:
        raise ValidationError("Invalid commodity.")
    if horizon < 1 or horizon > 24:
        raise ValidationError("Forecast horizon must be between 1 and 24 months.")
    if not CHOSEN_PARAMS_PATH.exists() or not EXOG_SCALER_PATH.exists():
        raise ModelFileMissing("ARIMA model metadata is missing.")

    model_path = ARIMA_MODEL_DIR / f"{commodity}_sarimax_results.pkl"
    if not model_path.exists():
        raise ModelFileMissing(f"Missing ARIMA model file for {commodity}.")

    params = pd.read_csv(CHOSEN_PARAMS_PATH)
    row = params[params["commodity"].str.lower().eq(commodity)]
    if row.empty:
        raise ModelFileMissing(f"Missing selected ARIMA parameters for {commodity}.")
    row = row.iloc[0]
    exog_set = row["exog_set"]
    transform = row["transform"]
    exog_cols = ARIMA_EXOG_SETS.get(exog_set, [])

    dates = _future_dates(horizon)
    future = _calendar_frame(dates)
    scaler = pd.read_csv(EXOG_SCALER_PATH)
    scaler = scaler[scaler["target"].eq(row["target_column"])]
    exog_future = _scale_exog(future, scaler, exog_cols)

    result = SARIMAXResults.load(model_path)
    if exog_future is None:
        forecast_result = result.get_forecast(steps=horizon)
    else:
        forecast_result = result.get_forecast(steps=horizon, exog=exog_future)
    forecast = forecast_result.predicted_mean.to_numpy(dtype=float)
    if transform == "log":
        forecast = np.exp(forecast)
    if len(forecast) == 0:
        raise APIException("Empty prediction output.")
    if not np.all(np.isfinite(forecast)):
        raise APIException("Invalid prediction output: forecast contains NaN or infinite values.")
    if np.any(forecast < 0):
        raise APIException("Invalid prediction output: forecast contains negative prices.")

    metric = _load_metric(commodity)
    return {
        "commodity": commodity,
        "forecast_dates": [d.strftime("%Y-%m-%d") for d in dates],
        "predicted_prices": [round(float(v), 2) for v in forecast],
        "model_used": "ARIMA",
        "horizon": horizon,
        "mae": metric["MAE"],
        "rmse": metric["RMSE"],
        "mape": metric["MAPE"],
    }
