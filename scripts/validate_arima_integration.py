import json
import os
import sys
from pathlib import Path

import django
import numpy as np
import pandas as pd
import scipy
import statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAXResults


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
MODELS_DIR = PROJECT_ROOT / "outputs" / "arima" / "models"
CHOSEN_PARAMS_PATH = PROJECT_ROOT / "outputs" / "arima" / "chosen_model_parameters.csv"

EXPECTED_CONFIGS = {
    "maize": {
        "target_column": "maize_price_ngn",
        "order": "(1, 1, 0)",
        "seasonal_order": "(0, 0, 0, 12)",
        "transform": "log",
        "exog_set": "none",
    },
    "onions": {
        "target_column": "onions_price_ngn",
        "order": "(0, 1, 0)",
        "seasonal_order": "(0, 0, 0, 12)",
        "transform": "log",
        "exog_set": "calendar",
    },
    "tomatoes": {
        "target_column": "tomatoes_price_ngn",
        "order": "(1, 0, 1)",
        "seasonal_order": "(1, 0, 0, 12)",
        "transform": "log",
        "exog_set": "calendar",
    },
}


def configure_django():
    sys.path.insert(0, str(BACKEND_ROOT))
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "farm_api.settings")
    django.setup()


def print_versions():
    print("Python:", sys.version.split()[0])
    print("NumPy:", np.__version__)
    print("Pandas:", pd.__version__)
    print("SciPy:", scipy.__version__)
    print("Statsmodels:", statsmodels.__version__)
    print("Django:", django.get_version())


def validate_model_files():
    print("\nModel loading")
    for commodity in EXPECTED_CONFIGS:
        path = MODELS_DIR / f"{commodity}_sarimax_results.pkl"
        print(f"- {commodity}: {path}")
        if not path.exists():
            raise FileNotFoundError(path)
        model = SARIMAXResults.load(path)
        order = getattr(model.model, "order", None)
        seasonal_order = getattr(model.model, "seasonal_order", None)
        print(
            "  OK | type={type_name} | nobs={nobs} | params={params} | "
            "order={order} | seasonal_order={seasonal_order}".format(
                type_name=type(model),
                nobs=getattr(model, "nobs", None),
                params=len(model.params),
                order=order,
                seasonal_order=seasonal_order,
            )
        )


def validate_configs():
    chosen = pd.read_csv(CHOSEN_PARAMS_PATH)
    print("\nConfiguration")
    for commodity, expected in EXPECTED_CONFIGS.items():
        row = chosen[chosen["commodity"].str.lower().eq(commodity)]
        if row.empty:
            raise AssertionError(f"Missing chosen model row for {commodity}")
        actual = row.iloc[0].to_dict()
        for key, expected_value in expected.items():
            actual_value = actual[key]
            if str(actual_value) != expected_value:
                raise AssertionError(
                    f"{commodity} {key}: expected {expected_value}, got {actual_value}"
                )
        print(f"- {commodity}: OK")


def validate_forecasts():
    from forecast.services import forecast_arima

    print("\nDirect forecast service")
    print("commodity | horizon | status | predictions")
    for commodity in EXPECTED_CONFIGS:
        for horizon in [1, 3, 6]:
            payload = forecast_arima(commodity, horizon)
            predictions = np.asarray(payload["predicted_prices"], dtype=float)
            if len(predictions) != horizon:
                raise AssertionError(f"{commodity} horizon {horizon}: wrong prediction count")
            if not np.all(np.isfinite(predictions)):
                raise AssertionError(f"{commodity} horizon {horizon}: non-finite prediction")
            if np.any(predictions < 0):
                raise AssertionError(f"{commodity} horizon {horizon}: negative prediction")
            if np.any(predictions < 10):
                raise AssertionError(f"{commodity} horizon {horizon}: likely log-scale prediction")
            print(f"{commodity} | {horizon} | OK | {json.dumps(payload['predicted_prices'])}")


def main():
    print_versions()
    validate_model_files()
    validate_configs()
    configure_django()
    validate_forecasts()


if __name__ == "__main__":
    main()
