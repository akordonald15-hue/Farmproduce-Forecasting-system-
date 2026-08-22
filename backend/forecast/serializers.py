from rest_framework import serializers

from .models import Commodity, ForecastResult, HistoricalPrice, ModelMetric, PredictionHistory


class CommoditySerializer(serializers.ModelSerializer):
    class Meta:
        model = Commodity
        fields = ["id", "name", "display_name", "unit"]


class HistoricalPriceSerializer(serializers.ModelSerializer):
    commodity = serializers.CharField(source="commodity.name")

    class Meta:
        model = HistoricalPrice
        fields = ["date", "commodity", "price"]


class ForecastRequestSerializer(serializers.Serializer):
    commodity = serializers.ChoiceField(choices=["maize", "onions", "tomatoes"])
    horizon = serializers.IntegerField(min_value=1, max_value=24)
    model = serializers.ChoiceField(choices=["ARIMA", "LSTM", "Informer"], required=False, default="ARIMA")


class ForecastResultSerializer(serializers.ModelSerializer):
    commodity = serializers.CharField(source="commodity.name")

    class Meta:
        model = ForecastResult
        fields = [
            "id",
            "commodity",
            "model_used",
            "horizon",
            "generated_at",
            "forecast_dates",
            "predicted_prices",
            "mae",
            "rmse",
            "mape",
        ]


class ModelMetricSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelMetric
        fields = ["model_name", "commodity", "mae", "rmse", "mape", "training_time_seconds", "inference_time_ms"]


class PredictionHistorySerializer(serializers.ModelSerializer):
    commodity = serializers.CharField(source="commodity.name")

    class Meta:
        model = PredictionHistory
        fields = [
            "id",
            "created_at",
            "commodity",
            "model_used",
            "horizon",
            "forecast_dates",
            "predicted_prices",
            "mae",
            "rmse",
            "mape",
        ]
