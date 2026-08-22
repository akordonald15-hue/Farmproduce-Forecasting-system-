import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import train_arima
import train_informer
import train_lstm


OUT_DIR = Path("outputs") / "comparison"
PLOT_DIR = OUT_DIR / "plots"
REPORT_PATH = Path("comparison_report.md")

MODELS = ["ARIMA", "LSTM", "Informer"]
COMMODITIES = ["maize", "onions", "tomatoes"]

# Observed completed training command wall-clock times from this project run.
# These include validation tuning plus final model fitting/evaluation artifact generation.
TRAINING_TIMES_SECONDS = {
    "ARIMA": 528.6,
    "LSTM": 282.6,
    "Informer": 162.9,
}


def ensure_dirs():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)


def load_metrics() -> pd.DataFrame:
    arima = pd.read_csv("outputs/arima/arima_metrics.csv")
    arima["model"] = "ARIMA"
    arima = arima[["model", "commodity", "MAE", "RMSE", "MAPE"]]

    lstm = pd.read_csv("outputs/lstm/lstm_metrics.csv")
    lstm = lstm[lstm["commodity"].isin(COMMODITIES)].copy()
    lstm["model"] = "LSTM"
    lstm = lstm[["model", "commodity", "MAE", "RMSE", "MAPE"]]

    informer = pd.read_csv("outputs/informer/informer_metrics.csv")
    informer = informer[informer["commodity"].isin(COMMODITIES)].copy()
    informer["model"] = "Informer"
    informer = informer[["model", "commodity", "MAE", "RMSE", "MAPE"]]

    out = pd.concat([arima, lstm, informer], ignore_index=True)
    out["commodity"] = out["commodity"].str.lower()
    return out


def add_overall_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        if model == "ARIMA":
            preds = pd.read_csv("outputs/arima/predictions/arima_test_predictions.csv")
        elif model == "LSTM":
            preds = pd.read_csv("outputs/lstm/predictions/lstm_test_predictions.csv")
        else:
            preds = pd.read_csv("outputs/informer/predictions/informer_test_predictions.csv")
        actual = preds["actual"].to_numpy(dtype=float)
        pred = preds["predicted"].to_numpy(dtype=float)
        err = pred - actual
        rows.append(
            {
                "model": model,
                "commodity": "overall_macro",
                "MAE": np.mean(np.abs(err)),
                "RMSE": np.sqrt(np.mean(err**2)),
                "MAPE": np.mean(np.abs(err / actual)) * 100,
            }
        )
    return pd.concat([metrics_df, pd.DataFrame(rows)], ignore_index=True)


def time_arima_inference(repeats: int = 30) -> dict:
    from statsmodels.tsa.statespace.sarimax import SARIMAXResults

    df = pd.read_csv("arima_dataset.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    df.index = df["date"].dt.to_period("M")
    test = df[df["split"].eq("test")]
    chosen = pd.read_csv("outputs/arima/chosen_model_parameters.csv")
    scaler_all = pd.read_csv("outputs/arima/exog_scaling_parameters.csv")
    loaded = []
    for _, row in chosen.iterrows():
        commodity = row["commodity"]
        target = row["target_column"]
        path = Path("outputs/arima/models") / f"{commodity}_sarimax_results.pkl"
        result = SARIMAXResults.load(path)
        exog_cols = train_arima.EXOG_SETS[row["exog_set"]]
        scaler = scaler_all[scaler_all["target"].eq(target)].copy()
        exog_test = train_arima.scale_exog(test, scaler, exog_cols)
        loaded.append((result, len(test), exog_test, row["transform"]))

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for result, steps, exog_test, transform in loaded:
            _ = train_arima.forecast_result(result, steps, exog_test, transform)
        times.append(time.perf_counter() - start)
    return {"mean_seconds": float(np.mean(times)), "std_seconds": float(np.std(times)), "repeats": repeats}


def time_lstm_inference(repeats: int = 100) -> dict:
    df = pd.read_csv("lstm_dataset.csv")
    scaler = pd.read_csv("outputs/feature_engineering/scaling_parameters.csv")
    checkpoint = torch.load("outputs/lstm/models/lstm_best_model.pt", map_location="cpu", weights_only=False)
    config = checkpoint["best_config"]
    feature_cols = checkpoint["feature_columns"]
    model = train_lstm.PriceLSTM(
        input_size=checkpoint["input_size"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        output_size=3,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    seq = train_lstm.make_sequences(df, feature_cols, config["lookback"])
    test_seq = train_lstm.subset_sequences(seq, "test")

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = train_lstm.predict(model, test_seq, scaler)
        times.append(time.perf_counter() - start)
    return {"mean_seconds": float(np.mean(times)), "std_seconds": float(np.std(times)), "repeats": repeats}


def time_informer_inference(repeats: int = 30) -> dict:
    panel = pd.read_csv("informer_dataset.csv")
    scaler = pd.read_csv("outputs/feature_engineering/scaling_parameters.csv")
    checkpoint = torch.load("outputs/informer/models/informer_best_model.pt", map_location="cpu", weights_only=False)
    config = checkpoint["best_config"]
    feature_cols = checkpoint["feature_columns"]
    wide = train_informer.build_wide_frame(panel)
    seq = train_informer.make_sequences(wide, feature_cols, config["seq_len"], config["label_len"])
    test_seq = train_informer.subset(seq, "test")
    model = train_informer.build_model(len(feature_cols), config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = train_informer.predict_raw(model, test_seq, scaler)
        times.append(time.perf_counter() - start)
    return {"mean_seconds": float(np.mean(times)), "std_seconds": float(np.std(times)), "repeats": repeats}


def markdown_table(df: pd.DataFrame, index: bool = False) -> str:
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


def plot_metric_bars(metrics_df: pd.DataFrame):
    plot_df = metrics_df[metrics_df["commodity"].isin(COMMODITIES)].copy()
    for metric in ["MAE", "RMSE", "MAPE"]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
        for ax, commodity in zip(axes, COMMODITIES):
            sub = plot_df[plot_df["commodity"].eq(commodity)].sort_values(metric)
            ax.bar(sub["model"], sub[metric], color=["#4c78a8", "#f58518", "#54a24b"][: len(sub)])
            ax.set_title(f"{commodity.title()} {metric}")
            ax.set_ylabel(metric)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle(f"Model Comparison by {metric}", y=1.04)
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"comparison_{metric.lower()}_by_commodity.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def plot_overall(metrics_df: pd.DataFrame, timing_df: pd.DataFrame):
    overall = metrics_df[metrics_df["commodity"].eq("overall_macro")].copy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["MAE", "RMSE", "MAPE"]):
        sub = overall.sort_values(metric)
        ax.bar(sub["model"], sub[metric], color="#4c78a8")
        ax.set_title(f"Overall {metric}")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "overall_metric_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sub = timing_df.sort_values("training_time_seconds")
    axes[0].bar(sub["model"], sub["training_time_seconds"], color="#f58518")
    axes[0].set_title("Observed Training Time")
    axes[0].set_ylabel("Seconds")
    axes[0].grid(axis="y", alpha=0.25)
    sub = timing_df.sort_values("inference_time_ms_per_test_batch")
    axes[1].bar(sub["model"], sub["inference_time_ms_per_test_batch"], color="#54a24b")
    axes[1].set_title("Measured Inference Time")
    axes[1].set_ylabel("ms per 8-month test batch")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "training_inference_time_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(metrics_df: pd.DataFrame, timing_df: pd.DataFrame, winners_df: pd.DataFrame):
    perf = metrics_df.copy()
    perf[["MAE", "RMSE", "MAPE"]] = perf[["MAE", "RMSE", "MAPE"]].round(3)
    timing = timing_df.copy()
    timing["training_time_seconds"] = timing["training_time_seconds"].round(3)
    timing["inference_time_ms_per_test_batch"] = timing["inference_time_ms_per_test_batch"].round(3)
    timing["inference_time_std_ms"] = timing["inference_time_std_ms"].round(3)

    strengths = pd.DataFrame(
        [
            {
                "model": "ARIMA",
                "strengths": "Strong small-data baseline; interpretable; excellent maize performance; fastest operationally after fitting.",
                "weaknesses": "Linear assumptions; weak on onions/tomatoes volatility; limited nonlinear covariate interactions.",
            },
            {
                "model": "LSTM",
                "strengths": "Learns nonlinear temporal patterns; best tomato performance; compact checkpoint.",
                "weaknesses": "Needs more data; poor maize performance; can overfit with many features and few sequences.",
            },
            {
                "model": "Informer",
                "strengths": "Existing ProbSparse Transformer implementation; best onion performance; supports encoder-decoder forecasting with known future covariates.",
                "weaknesses": "Too data-hungry for this 51-row monthly dataset; weakest maize and overall RMSE; heavier than ARIMA.",
            },
        ]
    )

    report = []
    report.append("# Model Performance Comparison Report\n")
    report.append("## Scope\n")
    report.append("- Compared trained ARIMA/SARIMA, LSTM, and Informer models using their saved test predictions and metrics.")
    report.append("- Test window: `2025-09-15` to `2026-04-15`, eight monthly target dates.")
    report.append("- Training-time values are observed completed command wall-clock times from this project run and include tuning plus artifact generation.")
    report.append("- Inference-time values were measured by loading saved models and repeatedly running the complete test-set forecast path after model load.\n")
    report.append("## Performance Metrics\n")
    report.append(markdown_table(perf, index=False))
    report.append("\n## Winners by Commodity and Metric\n")
    report.append(markdown_table(winners_df, index=False))
    report.append("\n## Training and Inference Time\n")
    report.append(markdown_table(timing, index=False))
    report.append("\n## Strengths and Weaknesses\n")
    report.append(markdown_table(strengths, index=False))
    report.append("\n## Why the Models Performed Differently\n")
    report.append("- **ARIMA/SARIMA performed best overall**, mainly because the dataset is very small. Classical autoregressive models often do well when the signal is dominated by recent level/trend and there are too few examples for deep learning to generalize.")
    report.append("- **Maize favored ARIMA strongly**. The selected ARIMA model captured the low, relatively smooth 2025-2026 maize regime far better than the neural models, which over-predicted after seeing earlier high maize regimes.")
    report.append("- **Tomatoes favored LSTM**. The LSTM learned a useful nonlinear mapping for the tomato series and achieved the lowest tomato MAE/RMSE/MAPE.")
    report.append("- **Onions favored Informer**. The Informer captured the onion test path better than the other models, likely helped by its encoder-decoder design and shared covariates, though it still had high error.")
    report.append("- The **Informer underperformed overall** because Transformer-style models are data hungry. With only a few dozen monthly observations, its capacity is high relative to the training data.")
    report.append("- The **LSTM also suffered from limited training sequences**, but its simpler recurrent structure was less brittle than the Informer for tomatoes.\n")
    report.append("## Deployment Recommendation\n")
    report.append("Use **ARIMA/SARIMA as the first deployment baseline** for this dataset. It has the best overall macro-average error, excellent maize accuracy, low operational complexity, and the most stable behavior on small monthly data.")
    report.append("\nFor a production roadmap:")
    report.append("- Deploy ARIMA/SARIMA as the conservative baseline.")
    report.append("- Keep LSTM as a candidate for tomatoes if commodity-specific deployment is allowed.")
    report.append("- Keep Informer experimental until substantially more monthly history or higher-frequency market data is available.")
    report.append("- Re-evaluate all models after adding more markets, longer history, or weekly/daily observations.\n")
    report.append("## Charts\n")
    report.append("- `outputs/comparison/plots/comparison_mae_by_commodity.png`")
    report.append("- `outputs/comparison/plots/comparison_rmse_by_commodity.png`")
    report.append("- `outputs/comparison/plots/comparison_mape_by_commodity.png`")
    report.append("- `outputs/comparison/plots/overall_metric_comparison.png`")
    report.append("- `outputs/comparison/plots/training_inference_time_comparison.png`")
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")


def main():
    ensure_dirs()
    metrics_df = add_overall_metrics(load_metrics())
    metrics_df.to_csv(OUT_DIR / "model_comparison_metrics.csv", index=False)

    print("Measuring ARIMA inference...")
    arima_time = time_arima_inference()
    print("Measuring LSTM inference...")
    lstm_time = time_lstm_inference()
    print("Measuring Informer inference...")
    informer_time = time_informer_inference()

    timing_rows = []
    for model, timing in zip(MODELS, [arima_time, lstm_time, informer_time]):
        timing_rows.append(
            {
                "model": model,
                "training_time_seconds": TRAINING_TIMES_SECONDS[model],
                "inference_time_ms_per_test_batch": timing["mean_seconds"] * 1000,
                "inference_time_std_ms": timing["std_seconds"] * 1000,
                "inference_repeats": timing["repeats"],
            }
        )
    timing_df = pd.DataFrame(timing_rows)
    timing_df.to_csv(OUT_DIR / "model_timing_comparison.csv", index=False)

    winner_rows = []
    for commodity in COMMODITIES + ["overall_macro"]:
        sub = metrics_df[metrics_df["commodity"].eq(commodity)]
        for metric in ["MAE", "RMSE", "MAPE"]:
            row = sub.loc[sub[metric].idxmin()]
            winner_rows.append(
                {
                    "commodity": commodity,
                    "metric": metric,
                    "best_model": row["model"],
                    "best_value": row[metric],
                }
            )
    winners_df = pd.DataFrame(winner_rows)
    winners_df.to_csv(OUT_DIR / "model_metric_winners.csv", index=False)

    plot_metric_bars(metrics_df)
    plot_overall(metrics_df, timing_df)
    write_report(metrics_df, timing_df, winners_df)

    validation = {
        "metrics_rows": int(len(metrics_df)),
        "timing_rows": int(len(timing_df)),
        "winner_rows": int(len(winners_df)),
        "plots_saved": int(len(list(PLOT_DIR.glob("*.png")))),
        "report_saved": REPORT_PATH.exists(),
    }
    (OUT_DIR / "comparison_validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print("Comparison complete.")
    print(metrics_df.round(3).to_string(index=False))
    print(timing_df.round(4).to_string(index=False))
    print(validation)


if __name__ == "__main__":
    main()
