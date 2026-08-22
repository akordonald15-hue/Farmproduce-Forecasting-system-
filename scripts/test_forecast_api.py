import json
import urllib.error
import urllib.request

import numpy as np


URL = "http://127.0.0.1:8000/api/forecast/"
COMMODITIES = ["maize", "onions", "tomatoes"]
HORIZONS = [1, 3, 6]


def post_forecast(commodity, horizon):
    body = json.dumps(
        {"commodity": commodity, "horizon": horizon, "model": "ARIMA"}
    ).encode("utf-8")
    request = urllib.request.Request(
        URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return response.status, payload


def main():
    print("commodity | horizon | status | predictions")
    for commodity in COMMODITIES:
        for horizon in HORIZONS:
            try:
                status, payload = post_forecast(commodity, horizon)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8")
                raise AssertionError(f"{commodity} {horizon}: HTTP {exc.code}: {detail}") from exc

            required = {
                "forecast_dates",
                "predicted_prices",
                "commodity",
                "model_used",
                "mae",
                "rmse",
                "mape",
                "horizon",
            }
            missing = required - payload.keys()
            if missing:
                raise AssertionError(f"{commodity} {horizon}: missing fields {sorted(missing)}")
            predictions = np.asarray(payload["predicted_prices"], dtype=float)
            if status != 201:
                raise AssertionError(f"{commodity} {horizon}: expected 201, got {status}")
            if len(predictions) != horizon:
                raise AssertionError(f"{commodity} {horizon}: wrong prediction count")
            if not np.all(np.isfinite(predictions)):
                raise AssertionError(f"{commodity} {horizon}: non-finite predictions")
            if np.any(predictions < 0):
                raise AssertionError(f"{commodity} {horizon}: negative predictions")
            if np.any(predictions < 10):
                raise AssertionError(f"{commodity} {horizon}: likely log-scale predictions")
            print(f"{commodity} | {horizon} | {status} | {json.dumps(payload['predicted_prices'])}")


if __name__ == "__main__":
    main()
