import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit, cross_val_score


DATA_PATH = Path("enhanced_farm_prices_dataset.csv")
OUT_DIR = Path("outputs") / "eda"
TARGETS = ["maize_price_ngn", "onions_price_ngn", "tomatoes_price_ngn"]


def savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def iqr_outliers(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    records = []
    for col in numeric_cols:
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            lower, upper = q1, q3
            mask = pd.Series(False, index=df.index)
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            mask = (df[col] < lower) | (df[col] > upper)
        for idx in df.index[mask]:
            records.append(
                {
                    "column": col,
                    "date": df.loc[idx, "date"].strftime("%Y-%m-%d"),
                    "value": df.loc[idx, col],
                    "lower_iqr_bound": lower,
                    "upper_iqr_bound": upper,
                }
            )
    return pd.DataFrame(records)


def top_abs_correlations(corr: pd.DataFrame, target: str, n: int = 10) -> pd.DataFrame:
    s = corr[target].drop(index=TARGETS, errors="ignore").drop(target, errors="ignore")
    s = s.dropna().sort_values(key=lambda x: x.abs(), ascending=False)
    out = s.head(n).rename("correlation").reset_index()
    out.columns = ["feature", "correlation"]
    return out


def seasonal_strength(series: pd.Series, months: pd.Series) -> float:
    monthly_means = series.groupby(months).mean()
    if series.var(ddof=0) == 0:
        return 0.0
    return float(monthly_means.var(ddof=0) / series.var(ddof=0))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Core tabular outputs
    summary = df.describe(include="all").transpose()
    summary.to_csv(OUT_DIR / "summary_statistics.csv")
    df.dtypes.astype(str).rename("dtype").to_csv(OUT_DIR / "data_types.csv")
    missing = df.isna().sum().rename("missing_count").to_frame()
    missing["missing_pct"] = (df.isna().mean() * 100).round(3)
    missing.to_csv(OUT_DIR / "missing_values.csv")

    corr = df[numeric_cols].corr()
    corr.to_csv(OUT_DIR / "correlation_matrix.csv")

    top_corr_tables = {}
    for target in TARGETS:
        top_corr = top_abs_correlations(corr, target)
        top_corr_tables[target] = top_corr
        top_corr.to_csv(OUT_DIR / f"top_correlations_{target}.csv", index=False)

    outliers = iqr_outliers(df, numeric_cols)
    outliers.to_csv(OUT_DIR / "iqr_outliers.csv", index=False)

    # Time series plot for all commodities
    plt.figure(figsize=(12, 6))
    for target in TARGETS:
        plt.plot(df["date"], df[target], marker="o", linewidth=2, label=target)
    plt.title("Farm Produce Prices Over Time")
    plt.xlabel("Date")
    plt.ylabel("Price (NGN)")
    plt.legend()
    savefig(OUT_DIR / "01_time_series_commodity_prices.png")

    # Separate normalized plot to compare shape without scale dominance.
    norm = df[["date"] + TARGETS].copy()
    for target in TARGETS:
        norm[target] = (norm[target] - norm[target].mean()) / norm[target].std(ddof=0)
    plt.figure(figsize=(12, 6))
    for target in TARGETS:
        plt.plot(norm["date"], norm[target], marker="o", linewidth=2, label=target)
    plt.title("Standardized Commodity Price Movements")
    plt.xlabel("Date")
    plt.ylabel("Z-score")
    plt.legend()
    savefig(OUT_DIR / "02_standardized_price_movements.png")

    # Monthly and yearly trends
    monthly_long = df.melt(id_vars=["date", "month", "year"], value_vars=TARGETS, var_name="commodity", value_name="price")
    plt.figure(figsize=(11, 6))
    sns.lineplot(data=monthly_long, x="month", y="price", hue="commodity", marker="o", errorbar=None)
    plt.title("Average Monthly Commodity Price Pattern")
    plt.xlabel("Month")
    plt.ylabel("Average price (NGN)")
    plt.xticks(range(1, 13))
    savefig(OUT_DIR / "03_monthly_trends.png")

    yearly = monthly_long.groupby(["year", "commodity"], as_index=False)["price"].mean()
    plt.figure(figsize=(11, 6))
    sns.lineplot(data=yearly, x="year", y="price", hue="commodity", marker="o")
    plt.title("Yearly Average Commodity Prices")
    plt.xlabel("Year")
    plt.ylabel("Average price (NGN)")
    savefig(OUT_DIR / "04_yearly_trends.png")

    # Seasonality boxplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    for ax, target in zip(axes, TARGETS):
        sns.boxplot(data=df, x="month", y=target, ax=ax, color="#8fbcd4")
        ax.set_title(f"Monthly Seasonality: {target}")
        ax.set_xlabel("")
        ax.set_ylabel("Price (NGN)")
    axes[-1].set_xlabel("Month")
    savefig(OUT_DIR / "05_monthly_seasonality_boxplots.png")

    # Calendar indicator comparisons
    indicator_cols = ["rainy_season_indicator", "planting_season_indicator", "harvest_season_indicator"]
    for indicator in indicator_cols:
        melted = df.melt(id_vars=[indicator], value_vars=TARGETS, var_name="commodity", value_name="price")
        plt.figure(figsize=(10, 5))
        sns.boxplot(data=melted, x=indicator, y="price", hue="commodity")
        plt.title(f"Commodity Prices by {indicator}")
        plt.xlabel(indicator)
        plt.ylabel("Price (NGN)")
        savefig(OUT_DIR / f"06_prices_by_{indicator}.png")

    # Correlation heatmap
    plt.figure(figsize=(18, 14))
    sns.heatmap(corr, cmap="vlag", center=0, linewidths=0.2, cbar_kws={"shrink": 0.8})
    plt.title("Correlation Heatmap for Numerical Variables")
    savefig(OUT_DIR / "07_feature_correlation_heatmap.png")

    # Target correlation bars
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, target in zip(axes, TARGETS):
        top = top_corr_tables[target].copy()
        sns.barplot(data=top, x="correlation", y="feature", ax=ax, hue="feature", palette="coolwarm", legend=False)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Top Correlations: {target}")
        ax.set_xlabel("Pearson correlation")
        ax.set_ylabel("")
    savefig(OUT_DIR / "08_top_target_correlations.png")

    # Feature distributions
    price_long = df.melt(value_vars=TARGETS, var_name="commodity", value_name="price")
    plt.figure(figsize=(11, 6))
    sns.histplot(data=price_long, x="price", hue="commodity", kde=True, bins=18, element="step")
    plt.title("Commodity Price Distributions")
    plt.xlabel("Price (NGN)")
    savefig(OUT_DIR / "09_price_distributions.png")

    external_cols = [c for c in numeric_cols if c not in TARGETS and c not in ["year", "month", "time_idx"]]
    chunks = [external_cols[:9], external_cols[9:18], external_cols[18:]]
    for i, cols in enumerate([c for c in chunks if c], start=1):
        n = len(cols)
        fig, axes = plt.subplots(math.ceil(n / 3), 3, figsize=(15, 4 * math.ceil(n / 3)))
        axes = np.array(axes).reshape(-1)
        for ax, col in zip(axes, cols):
            sns.histplot(df[col], kde=True, bins=16, ax=ax, color="#4f8f9f")
            ax.set_title(col)
        for ax in axes[len(cols):]:
            ax.axis("off")
        savefig(OUT_DIR / f"10_feature_distributions_{i}.png")

    # Outlier visualization for target prices
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, target in zip(axes, TARGETS):
        sns.boxplot(y=df[target], ax=ax, color="#e6a57e")
        ax.set_title(f"IQR Outlier View: {target}")
        ax.set_ylabel("Price (NGN)")
    savefig(OUT_DIR / "11_target_outlier_boxplots.png")

    # Pair plots where appropriate: keep it compact and interpretable.
    pair_cols = TARGETS + [
        "avg_temperature_c",
        "rainfall_mm",
        "inflation_yoy_pct",
        "usd_ngn_official_avg_rate",
        "pms_petrol_price_ngn_per_litre",
        "worldbank_food_price_index",
    ]
    pair_cols = [c for c in pair_cols if c in df.columns]
    pair_df = df[pair_cols].copy()
    sns.pairplot(pair_df, diag_kind="hist", corner=True, plot_kws={"s": 28, "alpha": 0.75})
    plt.suptitle("Pair Plot: Commodity Prices and Key External Features", y=1.02)
    savefig(OUT_DIR / "12_pairplot_key_features.png")

    # Random Forest diagnostic feature importance.
    rf_feature_cols = [
        c
        for c in numeric_cols
        if c not in TARGETS and c not in ["year"]
    ]
    rf_rows = []
    tscv = TimeSeriesSplit(n_splits=3)
    for target in TARGETS:
        X = df[rf_feature_cols]
        y = df[target]
        model = RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            min_samples_leaf=3,
            max_features="sqrt",
            n_jobs=-1,
        )
        scores = cross_val_score(model, X, y, cv=tscv, scoring="neg_mean_absolute_error")
        model.fit(X, y)
        perm = permutation_importance(
            model,
            X,
            y,
            n_repeats=5,
            random_state=42,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        imp = pd.DataFrame(
            {
                "target": target,
                "feature": rf_feature_cols,
                "gini_importance": model.feature_importances_,
                "permutation_importance_mean": perm.importances_mean,
                "permutation_importance_std": perm.importances_std,
                "cv_mae_mean": -scores.mean(),
                "cv_mae_std": scores.std(),
            }
        ).sort_values("permutation_importance_mean", ascending=False)
        rf_rows.append(imp)
        imp.to_csv(OUT_DIR / f"rf_feature_importance_{target}.csv", index=False)

        top = imp.head(12)
        plt.figure(figsize=(10, 6))
        sns.barplot(data=top, x="permutation_importance_mean", y="feature", color="#639fab")
        plt.title(f"Random Forest Diagnostic Feature Importance: {target}")
        plt.xlabel("Permutation importance, MAE decrease")
        plt.ylabel("")
        savefig(OUT_DIR / f"13_rf_importance_{target}.png")

    rf_all = pd.concat(rf_rows, ignore_index=True)
    rf_all.to_csv(OUT_DIR / "rf_feature_importance_all_targets.csv", index=False)

    # Report values
    target_stats = df[TARGETS].agg(["min", "max", "mean", "median", "std"]).round(3)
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
    seasonality.to_csv(OUT_DIR / "seasonality_summary.csv", index=False)

    # Compose concise but complete Markdown report.
    outlier_counts = outliers["column"].value_counts() if not outliers.empty else pd.Series(dtype=int)
    report = []
    report.append("# Exploratory Data Analysis Report\n")
    report.append("## Dataset Overview\n")
    report.append(f"- Source file: `{DATA_PATH}`")
    report.append(f"- Shape: `{df.shape[0]}` rows x `{df.shape[1]}` columns")
    report.append(f"- Date range: `{df['date'].min().date()}` to `{df['date'].max().date()}`")
    report.append(f"- Duplicate dates: `{int(df['date'].duplicated().sum())}`")
    report.append(f"- Missing values: `{int(df.isna().sum().sum())}`")
    report.append(f"- Numeric columns: `{len(numeric_cols)}`\n")
    report.append("## Columns and Data Types\n")
    report.append(df.dtypes.astype(str).to_frame("dtype").to_markdown())
    report.append("\n## Summary Statistics for Commodity Prices\n")
    report.append(target_stats.to_markdown())
    report.append("\n## Major Trends\n")
    report.append("- Maize prices are on a much larger numeric scale than onions and tomatoes, so normalized plots were also produced to compare movement patterns.")
    report.append("- Maize shows a sharp high-price regime around 2021-2022, followed by a steep drop in 2023 and lower, flatter values through 2024-2026.")
    report.append("- Onions and tomatoes trend upward into 2024-2025, then soften in early 2026.")
    report.append("- Yearly averages should be interpreted carefully because 2026 contains only January-April observations.\n")
    report.append("Yearly average prices:\n")
    report.append(yearly_pivot.to_markdown())
    report.append("\n## Seasonality\n")
    report.append("Seasonality was reviewed using monthly averages, monthly boxplots, and the derived rainy/planting/harvest indicators.")
    report.append(seasonality.to_markdown(index=False))
    report.append("- The monthly signal is present but should be treated cautiously because each month has only 5-6 observations.")
    report.append("- The calendar indicators are useful starting features, but they are assumptions rather than directly observed farm operations.\n")
    report.append("Monthly average prices:\n")
    report.append(monthly_pivot.to_markdown())
    report.append("\n## Relationships With External Variables\n")
    for target in TARGETS:
        report.append(f"\nTop absolute Pearson correlations for `{target}`:")
        report.append(top_corr_tables[target].round(4).to_markdown(index=False))
    report.append("\nCorrelation signs are descriptive, not causal. Several macro features trend strongly over time, so correlations may partly reflect shared time trends rather than direct influence.")
    report.append("\n## Random Forest Diagnostic Feature Importance\n")
    report.append("A simple Random Forest regression was run separately for each commodity as an EDA diagnostic. It used calendar, weather, economic, fuel, and food-index features, excluding all commodity price columns to avoid direct target leakage. This is not a forecasting model.")
    for target in TARGETS:
        imp = rf_all[rf_all["target"].eq(target)].head(8).copy()
        report.append(f"\nTop Random Forest features for `{target}`:")
        report.append(
            imp[
                [
                    "feature",
                    "permutation_importance_mean",
                    "permutation_importance_std",
                    "cv_mae_mean",
                ]
            ].round(4).to_markdown(index=False)
        )
    report.append("\n## Anomalies and Outliers\n")
    if outliers.empty:
        report.append("- No IQR outliers were detected across numeric columns.")
    else:
        report.append(f"- IQR outlier rows detected: `{len(outliers)}`.")
        report.append("- Columns with most IQR flags:")
        report.append(outlier_counts.head(15).to_frame("outlier_count").to_markdown())
        commodity_outliers = outliers[outliers["column"].isin(TARGETS)]
        if not commodity_outliers.empty:
            report.append("\nCommodity price outliers:")
            report.append(commodity_outliers.to_markdown(index=False))
    report.append("\n## Recommendations Before Training\n")
    report.append("- Use time-aware train/validation/test splits; avoid random row splits because this is a time series.")
    report.append("- Scale or normalize numeric features before Transformer training, especially because maize prices are much larger than onions/tomatoes.")
    report.append("- Consider predicting each commodity separately or using a multi-output setup with explicit commodity identifiers after reshaping to long format.")
    report.append("- Add lag features, rolling means, rolling volatility, and percentage changes for targets and key exogenous variables.")
    report.append("- Add holiday/festival/month-end market effects if relevant local market calendars are available.")
    report.append("- Keep weather features location-specific if the deployment market is Rivers/Port Harcourt; otherwise add market/location columns before model training.")
    report.append("- Treat 2026 as incomplete-year data when validating yearly trends.")
    report.append("- Review outlier rows before winsorizing or capping; do not remove them automatically because price shocks may be meaningful for forecasting.\n")
    report.append("## Generated Artifacts\n")
    for artifact in sorted(OUT_DIR.iterdir()):
        if artifact.is_file():
            report.append(f"- `{artifact.name}`")

    (OUT_DIR / "eda_report.md").write_text("\n".join(report), encoding="utf-8")

    print(f"EDA complete. Outputs written to {OUT_DIR.resolve()}")
    print(f"Shape: {df.shape}")
    print(f"Figures: {len(list(OUT_DIR.glob('*.png')))} PNG files")
    print(f"Report: {OUT_DIR / 'eda_report.md'}")


if __name__ == "__main__":
    main()
