from django.contrib import admin

from .models import Commodity, ForecastResult, HistoricalPrice, ModelMetric, PredictionHistory


admin.site.register(Commodity)
admin.site.register(HistoricalPrice)
admin.site.register(ForecastResult)
admin.site.register(ModelMetric)
admin.site.register(PredictionHistory)
