from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path("enhanced_farm_prices_dataset.csv")
OUT_DIR = Path("outputs") / "eda"
TARGETS = ["maize_price_ngn", "onions_price_ngn", "tomatoes_price_ngn"]


def md_table(df: pd.DataFrame, index: bool = True) -> str:
    table = df.copy()
    if index:
        table = table.reset_index()
        table.columns = [""] + [str(c) for c in table.columns[1:]]
    else:
        table.columns = [str(c) for c in table.columns]
    rows = [list(map(str, table.columns))]
    for _, row in table.iterrows():
        rows.append(["" if pd.isna(v) else str(v) for v in row.tolist()])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    header = "| " + " | ".join(rows[0][i].ljust(widths[i]) for i in range(len(widths))) + " |"
    sep = "| " + " | ".join("-" * widths[i] for i in range(len(widths))) + " |"
    body = ["| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(widths))) + " |" for row in rows[1:]]
    return "\n".join([header, sep] + body)


def seasonal_strength(series: pd.Series, months: pd.Series) -> float:
    monthly_means = series.groupby(months).mean()
    if series.var(ddof=0) == 0:
        return 0.0
    return float(monthly_means.var(ddof=0) / series.var(ddof=0))


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    target_stats = df[TARGETS].agg(["min", "max", "mean", "median", "std"]).round(3)

    monthly_long = df.melt(id_vars=["date", "month", "year"], value_vars=TARGETS, var_name="commodity", value_name="price")
    yearly = monthly_long.groupby(["year", "commodity"], as_index=False)["price"].mean()
    yearly_pivot = yearly.pivot(index="year", columns="commodity", values="price").round(3)
    monthly_pivot = monthly_long.groupby(["month", "commodity"])["price"].mean().unstack().round(3)
    seasonality = pd.DataFrame(
        {
            "target": TARGETS,
            "seasonal_strength_month_mean_variance_share": [
                seasonal_strength(df[t], df["month"]) for t in TARGETS
            ],
            "highest_avg_month": [int(monthly_pivot[t].idxmax()) for t in TARGETS],
            "lowest_avg_month": [int(monthly_pivot[t].idxmin()) for t in TARGETS],
        }
    ).round(4)

    top_corr = {
        target: pd.read_csv(OUT_DIR / f"top_correlations_{target}.csv").round(4)
        for target in TARGETS
    }
    rf_all = pd.read_csv(OUT_DIR / "rf_feature_importance_all_targets.csv")
    outliers_path = OUT_DIR / "iqr_outliers.csv"
    outliers = pd.read_csv(outliers_path) if outliers_path.exists() and outliers_path.stat().st_size else pd.DataFrame()

    report = []
    report.append("# Exploratory Data Analysis Report\n")
    report.append("## Dataset Overview\n")
    report.append(f"- Source file: `{DATA_PATH}`")
    report.append(f"- Shape: `{df.shape[0]}` rows x `{df.shape[1]}` columns")
    report.append(f"- Date range: `{df['date'].min().date()}` to `{df['date'].max().date()}`")
    report.append(f"- Duplicate dates: `{int(df['date'].duplicated().sum())}`")
    report.append(f"- Missing values: `{int(df.isna().sum().sum())}`")
    report.append(f"- Numeric columns: `{len(numeric_cols)}`")
    report.append("- Figures and supporting CSV tables are saved in this same directory.\n")

    report.append("## Columns and Data Types\n")
    report.append(md_table(df.dtypes.astype(str).to_frame("dtype")))

    report.append("\n## Summary Statistics for Commodity Prices\n")
    report.append(md_table(target_stats))

    report.append("\n## Major Trends\n")
    report.append("- Maize prices are on a much larger numeric scale than onions and tomatoes, so the standardized movement plot is important for comparing directions.")
    report.append("- Maize has a high-price regime in 2021-2022, drops sharply in 2023, and stays much lower through 2024-April 2026.")
    report.append("- Onions and tomatoes generally climb into 2024-2025, then soften in early 2026.")
    report.append("- 2026 yearly averages are partial-year values because the dataset ends in April 2026.\n")
    report.append("Yearly average prices:\n")
    report.append(md_table(yearly_pivot))

    report.append("\n## Seasonality\n")
    report.append("Monthly means, month-level boxplots, and rainy/planting/harvest indicators were reviewed.")
    report.append(md_table(seasonality, index=False))
    report.append("- The seasonality signal is visible but limited by sample size: each calendar month has only 5-6 observations.")
    report.append("- Calendar indicators should be treated as prior assumptions, not direct observations of farm activity.\n")
    report.append("Monthly average prices:\n")
    report.append(md_table(monthly_pivot))

    report.append("\n## Relationships With Weather and Economic Variables\n")
    report.append("- Correlations with exchange rate, inflation, fuel, and food-price-index features are meaningful screening signals, but they are not causal proof.")
    report.append("- Several economic variables move strongly over time, so they may correlate with prices because of shared trend rather than direct short-term response.")
    report.append("- Weather features are Port Harcourt-specific and align monthly; their influence should be re-tested after lag and rolling-window feature engineering.\n")
    for target in TARGETS:
        report.append(f"Top absolute Pearson correlations for `{target}`:")
        report.append(md_table(top_corr[target], index=False))
        report.append("")

    report.append("## Random Forest Diagnostic Feature Importance\n")
    report.append("A simple Random Forest regression was used only as an EDA diagnostic. It excluded all commodity price columns from the feature matrix to avoid direct target leakage and did not train a forecasting model.")
    for target in TARGETS:
        imp = rf_all[rf_all["target"].eq(target)].sort_values("permutation_importance_mean", ascending=False).head(8)
        report.append(f"\nTop Random Forest diagnostic features for `{target}`:")
        report.append(
            md_table(
                imp[
                    [
                        "feature",
                        "permutation_importance_mean",
                        "permutation_importance_std",
                        "cv_mae_mean",
                    ]
                ].round(4),
                index=False,
            )
        )

    report.append("\n## Anomalies and Outliers\n")
    if outliers.empty:
        report.append("- No IQR outliers were detected across numeric variables.")
    else:
        report.append(f"- IQR outlier rows detected: `{len(outliers)}`.")
        counts = outliers["column"].value_counts().to_frame("outlier_count")
        report.append(md_table(counts.head(15)))
        commodity_outliers = outliers[outliers["column"].isin(TARGETS)]
        if not commodity_outliers.empty:
            report.append("\nCommodity price outliers:")
            report.append(md_table(commodity_outliers, index=False))
        else:
            report.append("- No original commodity price columns were flagged by IQR.")

    report.append("\n## Recommendations Before Training\n")
    report.append("- Use time-aware train/validation/test splits; avoid random row splitting.")
    report.append("- Scale all numeric features before Transformer training because feature magnitudes differ sharply.")
    report.append("- Consider reshaping to long format with a commodity identifier if you want one global model across maize, onions, and tomatoes.")
    report.append("- Add lag features, rolling averages, rolling volatility, month-over-month changes, and year-over-year changes.")
    report.append("- Test lagged weather and macro variables; same-month relationships may be weaker than delayed effects.")
    report.append("- Keep the original price values unchanged; review outliers manually before capping because shocks may be useful signals.")
    report.append("- Treat season indicators as approximate. Replace them with observed local planting/harvest calendars if those become available.")
    report.append("- Consider adding market/location identifiers before deployment if forecasts are meant for multiple markets.\n")

    report.append("## Generated Artifacts\n")
    for artifact in sorted(OUT_DIR.iterdir()):
        if artifact.is_file():
            report.append(f"- `{artifact.name}`")

    (OUT_DIR / "eda_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'eda_report.md'}")


if __name__ == "__main__":
    main()
