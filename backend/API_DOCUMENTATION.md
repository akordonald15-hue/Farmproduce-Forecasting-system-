# Farm Produce Forecasting API

Base URL for local development:

```text
http://127.0.0.1:8000/api/
```

Interactive OpenAPI docs:

```text
http://127.0.0.1:8000/api/docs/
```

## Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health/` | API health check |
| GET | `/api/commodities/` | List available commodities |
| GET | `/api/historical-prices/?commodity=all` | Historical monthly prices |
| POST | `/api/forecast/` | Generate ARIMA/SARIMA forecast |
| GET | `/api/model-metrics/` | Model metrics from database |
| GET | `/api/model-comparison/` | ARIMA/LSTM/Informer comparison results |
| GET | `/api/prediction-history/` | Previously generated forecasts |

## Forecast Request

```json
{
  "commodity": "maize",
  "horizon": 6,
  "model": "ARIMA"
}
```

Valid commodities:

```text
maize, onions, tomatoes
```

Valid horizon:

```text
1 to 24 months
```

ARIMA/SARIMA is the deployed forecasting model. LSTM and Informer are exposed through model comparison endpoints for academic evaluation.

The deployed ARIMA/SARIMAX artifacts are stored in `outputs/arima/models/` and loaded with `SARIMAXResults.load()`. Maize uses no exogenous variables; onions and tomatoes use stored calendar exogenous scaling parameters from `outputs/arima/exog_scaling_parameters.csv`. Forecasts are generated in log model space and converted back to non-negative NGN prices before being returned.

## Forecast Response

```json
{
  "id": 1,
  "commodity": "maize",
  "model_used": "ARIMA",
  "horizon": 3,
  "forecast_dates": ["2026-05-15", "2026-06-15", "2026-07-15"],
  "predicted_prices": [1753.0, 1685.57, 1620.74],
  "mae": 104.42,
  "rmse": 128.94,
  "mape": 6.66
}
```

## Error Handling

The API validates:

- Invalid commodity names
- Invalid forecast horizons
- Missing ARIMA model files
- Empty forecast outputs
- Non-deployed model choices for future forecast generation
