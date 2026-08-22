from pathlib import Path

import pandas as pd
from django.conf import settings
from drf_spectacular.utils import extend_schema
from rest_framework import status
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import Commodity, ForecastResult, HistoricalPrice, ModelMetric, PredictionHistory
from .serializers import (
    CommoditySerializer,
    ForecastRequestSerializer,
    ForecastResultSerializer,
    HistoricalPriceSerializer,
    ModelMetricSerializer,
    PredictionHistorySerializer,
)
from .services import forecast_arima


PROJECT_ROOT = settings.BASE_DIR.parent


@api_view(["GET"])
def health(request):
    return Response({"status": "ok", "service": "farm-price-forecast-api"})


class CommodityListView(APIView):
    @extend_schema(responses=CommoditySerializer(many=True))
    def get(self, request):
        return Response(CommoditySerializer(Commodity.objects.all(), many=True).data)


class HistoricalPriceView(APIView):
    @extend_schema(responses=HistoricalPriceSerializer(many=True))
    def get(self, request):
        commodity = request.query_params.get("commodity", "all").lower()
        qs = HistoricalPrice.objects.select_related("commodity").all()
        if commodity != "all":
            qs = qs.filter(commodity__name=commodity)
        return Response(HistoricalPriceSerializer(qs, many=True).data)


class ForecastView(APIView):
    @extend_schema(request=ForecastRequestSerializer, responses=ForecastResultSerializer)
    def post(self, request):
        serializer = ForecastRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        commodity_name = serializer.validated_data["commodity"]
        horizon = serializer.validated_data["horizon"]
        model_choice = serializer.validated_data.get("model", "ARIMA")

        if model_choice != "ARIMA":
            return Response(
                {
                    "detail": "Future forecast generation is deployed with ARIMA/SARIMA. "
                    "LSTM and Informer are available through model comparison endpoints."
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        payload = forecast_arima(commodity_name, horizon)
        commodity = Commodity.objects.get(name=commodity_name)
        result = ForecastResult.objects.create(
            commodity=commodity,
            model_used=payload["model_used"],
            horizon=horizon,
            forecast_dates=payload["forecast_dates"],
            predicted_prices=payload["predicted_prices"],
            mae=payload["mae"],
            rmse=payload["rmse"],
            mape=payload["mape"],
        )
        PredictionHistory.objects.create(
            commodity=commodity,
            model_used=payload["model_used"],
            horizon=horizon,
            forecast_dates=payload["forecast_dates"],
            predicted_prices=payload["predicted_prices"],
            mae=payload["mae"],
            rmse=payload["rmse"],
            mape=payload["mape"],
        )
        return Response(ForecastResultSerializer(result).data, status=status.HTTP_201_CREATED)


class ModelMetricView(APIView):
    @extend_schema(responses=ModelMetricSerializer(many=True))
    def get(self, request):
        qs = ModelMetric.objects.all()
        return Response(ModelMetricSerializer(qs, many=True).data)


class ModelComparisonView(APIView):
    def get(self, request):
        comparison_path = PROJECT_ROOT / "outputs" / "comparison" / "model_comparison_metrics.csv"
        winners_path = PROJECT_ROOT / "outputs" / "comparison" / "model_metric_winners.csv"
        timing_path = PROJECT_ROOT / "outputs" / "comparison" / "model_timing_comparison.csv"
        data = {
            "metrics": [],
            "winners": [],
            "timing": [],
            "recommendation": "ARIMA/SARIMA is recommended as the default deployment model.",
        }
        if comparison_path.exists():
            data["metrics"] = pd.read_csv(comparison_path).round(4).to_dict(orient="records")
        if winners_path.exists():
            data["winners"] = pd.read_csv(winners_path).round(4).to_dict(orient="records")
        if timing_path.exists():
            data["timing"] = pd.read_csv(timing_path).round(4).to_dict(orient="records")
        return Response(data)


class PredictionHistoryView(APIView):
    @extend_schema(responses=PredictionHistorySerializer(many=True))
    def get(self, request):
        qs = PredictionHistory.objects.select_related("commodity").all()
        return Response(PredictionHistorySerializer(qs, many=True).data)
