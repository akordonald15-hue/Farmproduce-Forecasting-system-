# Farm Produce Price Forecasting System

Web application for local farm produce price forecasting using completed ARIMA/SARIMA, LSTM, and Informer experiments.

The deployed forecast endpoint uses **ARIMA/SARIMA** by default because it was the best overall model. LSTM and Informer results remain available for comparison and project defense.

## Project Structure

```text
backend/      Django + Django REST Framework API
frontend/     React dashboard with Recharts
screenshots/  Folder for project defense screenshots
outputs/      Saved ML model artifacts, metrics, predictions, and plots
```

## Backend Setup

```powershell
cd backend
..\.venv\Scripts\python.exe manage.py migrate
..\.venv\Scripts\python.exe manage.py seed_data
..\.venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

API docs:

```text
http://127.0.0.1:8000/api/docs/
```

Important endpoints:

```text
GET  /api/commodities/
GET  /api/historical-prices/
POST /api/forecast/
GET  /api/model-comparison/
GET  /api/prediction-history/
```

## Frontend Setup

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Frontend URL:

```text
http://127.0.0.1:5173/
```

## Demo Flow

1. Open the frontend dashboard.
2. Go to Forecast.
3. Select `maize`, `onions`, or `tomatoes`.
4. Select a forecast horizon.
5. Use ARIMA as the deployed model.
6. Generate forecast.
7. Review chart and forecast table.
8. Open Prediction History to confirm the result was saved.
9. Open Model Performance to compare ARIMA, LSTM, and Informer.

## Notes

- The web app does not retrain models.
- ARIMA/SARIMA model files are loaded from `outputs/arima/models/`.
- ARIMA/SARIMAX artifacts are loaded with `SARIMAXResults.load()`.
- The local backend environment uses Python 3.13 with NumPy 2.1.3, Pandas 2.2.3, SciPy 1.16.3, and Statsmodels 0.14.6.
- Maize uses no exogenous variables. Onions and tomatoes use calendar exogenous variables from `outputs/arima/exog_scaling_parameters.csv`.
- The ARIMA/SARIMAX models use a log target transform; forecasts are converted back to NGN prices with `exp()` before API responses are returned.
- Forecast validation rejects NaN, infinite, and negative predictions.
- Historical prices and model metrics are seeded into SQLite for development.
- SQLite is used for local development; PostgreSQL can be configured later through Django settings.

## Backend Tests

```powershell
cd backend
..\.venv\Scripts\python.exe manage.py check
..\.venv\Scripts\python.exe manage.py test forecast
```

Direct ARIMA artifact and service validation:

```powershell
..\.venv\Scripts\python.exe ..\scripts\validate_arima_integration.py
```

Forecast API validation, with the Django server running:

```powershell
..\.venv\Scripts\python.exe ..\scripts\test_forecast_api.py
```
