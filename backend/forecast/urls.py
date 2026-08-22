from django.urls import path

from .views import (
    CommodityListView,
    ForecastView,
    HistoricalPriceView,
    ModelComparisonView,
    ModelMetricView,
    PredictionHistoryView,
    health,
)

urlpatterns = [
    path("health/", health, name="health"),
    path("commodities/", CommodityListView.as_view(), name="commodities"),
    path("historical-prices/", HistoricalPriceView.as_view(), name="historical-prices"),
    path("forecast/", ForecastView.as_view(), name="forecast"),
    path("model-metrics/", ModelMetricView.as_view(), name="model-metrics"),
    path("model-comparison/", ModelComparisonView.as_view(), name="model-comparison"),
    path("prediction-history/", PredictionHistoryView.as_view(), name="prediction-history"),
]
