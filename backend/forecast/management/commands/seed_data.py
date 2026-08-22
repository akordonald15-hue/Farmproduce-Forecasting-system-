from pathlib import Path

import pandas as pd
from django.conf import settings
from django.core.management.base import BaseCommand

from forecast.models import Commodity, HistoricalPrice, ModelMetric


class Command(BaseCommand):
    help = "Seed commodities, historical prices, and model metrics from prepared project artifacts."

    def handle(self, *args, **options):
        root = settings.BASE_DIR.parent
        enhanced_path = root / "enhanced_farm_prices_dataset.csv"
        metrics_path = root / "outputs" / "comparison" / "model_comparison_metrics.csv"
        timing_path = root / "outputs" / "comparison" / "model_timing_comparison.csv"

        commodities = {
            "maize": ("Maize", "maize_price_ngn"),
            "onions": ("Onions", "onions_price_ngn"),
            "tomatoes": ("Tomatoes", "tomatoes_price_ngn"),
        }
        for name, (display, _) in commodities.items():
            Commodity.objects.update_or_create(
                name=name,
                defaults={"display_name": display, "unit": "NGN"},
            )

        if enhanced_path.exists():
            df = pd.read_csv(enhanced_path, parse_dates=["date"])
            for name, (_, col) in commodities.items():
                commodity = Commodity.objects.get(name=name)
                for _, row in df.iterrows():
                    HistoricalPrice.objects.update_or_create(
                        commodity=commodity,
                        date=row["date"].date(),
                        defaults={"price": float(row[col])},
                    )
            self.stdout.write(self.style.SUCCESS("Seeded historical prices."))
        else:
            self.stdout.write(self.style.WARNING(f"Missing {enhanced_path}"))

        timing = pd.DataFrame()
        if timing_path.exists():
            timing = pd.read_csv(timing_path)

        if metrics_path.exists():
            metrics = pd.read_csv(metrics_path)
            for _, row in metrics.iterrows():
                timing_row = timing[timing["model"].eq(row["model"])]
                train_time = None
                infer_time = None
                if not timing_row.empty:
                    train_time = float(timing_row.iloc[0]["training_time_seconds"])
                    infer_time = float(timing_row.iloc[0]["inference_time_ms_per_test_batch"])
                ModelMetric.objects.update_or_create(
                    model_name=row["model"],
                    commodity=row["commodity"],
                    defaults={
                        "mae": float(row["MAE"]),
                        "rmse": float(row["RMSE"]),
                        "mape": float(row["MAPE"]),
                        "training_time_seconds": train_time,
                        "inference_time_ms": infer_time,
                    },
                )
            self.stdout.write(self.style.SUCCESS("Seeded model metrics."))
        else:
            self.stdout.write(self.style.WARNING(f"Missing {metrics_path}"))

        self.stdout.write(self.style.SUCCESS("Seed complete."))
