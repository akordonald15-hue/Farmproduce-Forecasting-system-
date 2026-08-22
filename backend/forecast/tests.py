import numpy as np
from django.test import TestCase
from rest_framework.exceptions import ValidationError
from rest_framework.test import APIClient
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

from .models import Commodity
from .services import ARIMA_MODEL_DIR, forecast_arima


COMMODITIES = ["maize", "onions", "tomatoes"]


class ArimaForecastTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        for name in COMMODITIES:
            Commodity.objects.create(name=name, display_name=name.title(), unit="NGN")

    def assert_valid_forecast(self, payload, commodity, horizon):
        self.assertEqual(payload["commodity"], commodity)
        self.assertEqual(payload["model_used"], "ARIMA")
        self.assertEqual(payload["horizon"], horizon)
        self.assertEqual(len(payload["forecast_dates"]), horizon)
        self.assertEqual(len(payload["predicted_prices"]), horizon)
        predictions = np.asarray(payload["predicted_prices"], dtype=float)
        self.assertTrue(np.all(np.isfinite(predictions)))
        self.assertTrue(np.all(predictions >= 0))
        self.assertTrue(np.all(predictions > 10))

    def test_model_files_exist_and_load(self):
        for commodity in COMMODITIES:
            path = ARIMA_MODEL_DIR / f"{commodity}_sarimax_results.pkl"
            self.assertTrue(path.exists(), f"Missing model file: {path}")
            model = SARIMAXResults.load(path)
            self.assertGreater(model.nobs, 0)
            self.assertGreater(len(model.params), 0)

    def test_service_forecasts_for_required_horizons(self):
        for commodity in COMMODITIES:
            for horizon in [1, 3, 6]:
                with self.subTest(commodity=commodity, horizon=horizon):
                    payload = forecast_arima(commodity, horizon)
                    self.assert_valid_forecast(payload, commodity, horizon)

    def test_invalid_commodity(self):
        with self.assertRaises(ValidationError):
            forecast_arima("cassava", 1)

    def test_forecast_api_response_contract(self):
        client = APIClient()
        for commodity in COMMODITIES:
            response = client.post(
                "/api/forecast/",
                {"commodity": commodity, "horizon": 3, "model": "ARIMA"},
                format="json",
            )
            self.assertEqual(response.status_code, 201, response.content)
            data = response.json()
            for field in [
                "forecast_dates",
                "predicted_prices",
                "commodity",
                "model_used",
                "mae",
                "rmse",
                "mape",
                "horizon",
            ]:
                self.assertIn(field, data)
            self.assert_valid_forecast(data, commodity, 3)
