import itertools
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


DATA_PATH = Path("lstm_dataset.csv")
SCALER_PATH = Path("outputs") / "feature_engineering" / "scaling_parameters.csv"
OUT_DIR = Path("outputs") / "lstm"
MODEL_DIR = OUT_DIR / "models"
PLOT_DIR = OUT_DIR / "plots"
PRED_DIR = OUT_DIR / "predictions"
HISTORY_DIR = OUT_DIR / "history"
REPORT_PATH = Path("lstm_report.md")

TARGETS = ["maize_price_ngn", "onions_price_ngn", "tomatoes_price_ngn"]
SCALED_TARGETS = [f"scaled_{c}" for c in TARGETS]
COMMODITIES = ["maize", "onions", "tomatoes"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


class PriceLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float, output_size: int):
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=effective_dropout,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last)


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(np.mean(np.abs(err / actual)) * 100),
    }


def ensure_dirs():
    for p in [OUT_DIR, MODEL_DIR, PLOT_DIR, PRED_DIR, HISTORY_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    scaled_cols = [c for c in df.columns if c.startswith("scaled_")]
    binary_cols = [
        "rainy_season_indicator",
        "planting_season_indicator",
        "harvest_season_indicator",
        "is_start_of_year",
        "is_end_of_year",
    ]
    cyclical_cols = ["month_sin", "month_cos", "quarter_sin", "quarter_cos"]
    return scaled_cols + binary_cols + cyclical_cols


def make_sequences(df: pd.DataFrame, feature_cols: list[str], lookback: int):
    X, y_scaled, y_raw, dates, splits = [], [], [], [], []
    features = df[feature_cols].to_numpy(dtype=np.float32)
    targets_scaled = df[SCALED_TARGETS].to_numpy(dtype=np.float32)
    targets_raw = df[TARGETS].to_numpy(dtype=np.float32)
    for i in range(lookback, len(df)):
        X.append(features[i - lookback : i])
        y_scaled.append(targets_scaled[i])
        y_raw.append(targets_raw[i])
        dates.append(df.loc[i, "date"])
        splits.append(df.loc[i, "split"])
    return {
        "X": np.asarray(X, dtype=np.float32),
        "y_scaled": np.asarray(y_scaled, dtype=np.float32),
        "y_raw": np.asarray(y_raw, dtype=np.float32),
        "dates": np.asarray(dates),
        "splits": np.asarray(splits),
    }


def subset_sequences(seq: dict, split: str):
    mask = seq["splits"] == split
    return {
        "X": seq["X"][mask],
        "y_scaled": seq["y_scaled"][mask],
        "y_raw": seq["y_raw"][mask],
        "dates": seq["dates"][mask],
        "splits": seq["splits"][mask],
    }


def make_loader(X, y, batch_size: int, shuffle: bool):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate_loss(model, X, y, criterion):
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X))
        loss = criterion(pred, torch.from_numpy(y)).item()
    return loss


def train_one_config(train_seq, val_seq, input_size: int, config: dict):
    set_seed(42)
    model = PriceLSTM(
        input_size=input_size,
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        output_size=len(TARGETS),
    )
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    train_loader = make_loader(train_seq["X"], train_seq["y_scaled"], config["batch_size"], shuffle=True)

    best_state = None
    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history = []

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss = evaluate_loss(model, val_seq["X"], val_seq["y_scaled"], criterion)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

        if val_loss < best_val - config["min_delta"]:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= config["patience"]:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_val, best_epoch


def inverse_scaled_targets(y_scaled: np.ndarray, scaler_df: pd.DataFrame) -> np.ndarray:
    params = scaler_df.set_index("column")
    out = np.zeros_like(y_scaled, dtype=np.float64)
    for i, target in enumerate(TARGETS):
        mean = params.loc[target, "mean_train"]
        std = params.loc[target, "std_train"]
        out[:, i] = y_scaled[:, i] * std + mean
    return out


def predict(model, seq: dict, scaler_df: pd.DataFrame):
    model.eval()
    with torch.no_grad():
        pred_scaled = model(torch.from_numpy(seq["X"])).numpy()
    pred_raw = inverse_scaled_targets(pred_scaled, scaler_df)
    return pred_scaled, np.clip(pred_raw, 0, None)


def plot_training_history(history: pd.DataFrame):
    plt.figure(figsize=(9, 5))
    plt.plot(history["epoch"], history["train_loss"], label="Train loss")
    plt.plot(history["epoch"], history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss on scaled targets")
    plt.title("LSTM Training History")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "lstm_training_history.png", dpi=180, bbox_inches="tight")
    plt.close()


def plot_predictions(pred_df: pd.DataFrame):
    for commodity in COMMODITIES:
        sub = pred_df[pred_df["commodity"].eq(commodity)].copy()
        dates = pd.to_datetime(sub["date"])
        plt.figure(figsize=(10, 5))
        plt.plot(dates, sub["actual"], marker="o", linewidth=2, label="Actual")
        plt.plot(dates, sub["predicted"], marker="o", linewidth=2, label="Predicted")
        plt.title(f"LSTM Test Forecast: {commodity.title()}")
        plt.xlabel("Date")
        plt.ylabel("Price (NGN)")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"{commodity}_actual_vs_predicted.png", dpi=180, bbox_inches="tight")
        plt.close()


def make_prediction_frame(seq: dict, pred_raw: np.ndarray) -> pd.DataFrame:
    rows = []
    for row_idx, date in enumerate(seq["dates"]):
        for target_idx, commodity in enumerate(COMMODITIES):
            actual = float(seq["y_raw"][row_idx, target_idx])
            predicted = float(pred_raw[row_idx, target_idx])
            rows.append(
                {
                    "date": date,
                    "split": seq["splits"][row_idx],
                    "commodity": commodity,
                    "target_column": TARGETS[target_idx],
                    "actual": actual,
                    "predicted": predicted,
                    "error": predicted - actual,
                    "absolute_error": abs(predicted - actual),
                    "absolute_percentage_error": abs(predicted - actual) / actual * 100,
                }
            )
    return pd.DataFrame(rows)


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


def write_report(best_config, best_history, tuning_df, metrics_df, feature_cols, sequence_summary):
    report = []
    report.append("# LSTM Forecasting Report\n")
    report.append("## Dataset and Split\n")
    report.append("- Source dataset: `lstm_dataset.csv`.")
    report.append("- Used the prepared chronological train/validation/test split.")
    report.append("- Sequences are assigned to train/validation/test by the split of the prediction target row.")
    report.append("- Historical context from earlier rows is used as past context only; no future target rows are included in an input sequence.\n")

    report.append("## Architecture\n")
    report.append("- Framework: PyTorch.")
    report.append("- Model type: multi-output LSTM.")
    report.append("- Input shape: `[batch, lookback_window, num_features]`.")
    report.append("- Output: three scaled targets predicted jointly: maize, onions, tomatoes.")
    report.append("- LSTM final hidden state passes through `LayerNorm` and a linear output head.")
    report.append("- Loss: mean squared error on train-only scaled target values.")
    report.append("- Optimizer: AdamW with gradient clipping at norm `1.0`.\n")

    report.append("## Best Hyperparameters\n")
    report.append(markdown_table(pd.DataFrame([best_config]), index=False))
    report.append(f"\nInput feature count: `{len(feature_cols)}`.")
    report.append(f"Sequence summary: `{sequence_summary}`.\n")

    report.append("## Hyperparameter Tuning\n")
    report.append("- Hyperparameters were selected by lowest validation RMSE on raw-scale prices after inverse scaling.")
    report.append("- Early stopping monitored validation loss on scaled targets.\n")
    report.append(markdown_table(tuning_df.sort_values("validation_RMSE").round(6), index=False))

    report.append("\n## Training History for Best Model\n")
    report.append(f"- Best epoch: `{int(best_config['best_epoch'])}`.")
    report.append(f"- Epochs run: `{len(best_history)}`.")
    report.append(f"- Best validation scaled MSE: `{best_config['best_val_loss']:.6f}`.\n")
    report.append(markdown_table(best_history.tail(15).round(6), index=False))

    report.append("\n## Test Performance\n")
    report.append(markdown_table(metrics_df.round(6), index=False))

    report.append("\n## Strengths\n")
    report.append("- The model can learn nonlinear relationships across commodity price histories and external variables.")
    report.append("- Multi-output training lets maize, onions, and tomatoes share temporal representations.")
    report.append("- Early stopping reduces overfitting risk on a very small monthly dataset.")
    report.append("- Train-only scaling avoids leakage from validation/test distributions.\n")

    report.append("## Weaknesses\n")
    report.append("- The dataset is small for an LSTM; even after sequence creation there are few training examples.")
    report.append("- Test coverage is only eight months, so metrics are sensitive to short-term shocks.")
    report.append("- The model uses observed historical covariates; real future forecasting will require known future calendar features and forecast/scenario values for unknown exogenous variables.")
    report.append("- Neural models may still overfit despite early stopping because the feature space is large relative to the sample size.\n")

    report.append("## Saved Artifacts\n")
    report.append("- Trained model checkpoint: `outputs/lstm/models/lstm_best_model.pt`.")
    report.append("- Predictions: `outputs/lstm/predictions/lstm_test_predictions.csv`.")
    report.append("- Metrics: `outputs/lstm/lstm_metrics.csv`.")
    report.append("- Training history: `outputs/lstm/history/lstm_best_training_history.csv`.")
    report.append("- Hyperparameter tuning results: `outputs/lstm/lstm_tuning_results.csv`.")
    report.append("- Plots: `outputs/lstm/plots/*`.")

    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")


def main():
    ensure_dirs()
    set_seed(42)
    df = pd.read_csv(DATA_PATH)
    scaler_df = pd.read_csv(SCALER_PATH)
    feature_cols = get_feature_columns(df)

    base_config = {
        "batch_size": 8,
        "max_epochs": 300,
        "patience": 30,
        "min_delta": 1e-5,
        "weight_decay": 1e-4,
    }
    grid = []
    for lookback, hidden_size, num_layers, lr in itertools.product(
        [3, 6, 12],
        [16, 32],
        [1, 2],
        [0.003, 0.001],
    ):
        dropout = 0.2 if num_layers > 1 else 0.0
        cfg = dict(base_config)
        cfg.update(
            {
                "lookback": lookback,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "dropout": dropout,
                "lr": lr,
            }
        )
        grid.append(cfg)

    tuning_records = []
    best = None
    best_model = None
    best_history = None
    best_sequences = None

    for idx, config in enumerate(grid, start=1):
        seq = make_sequences(df, feature_cols, config["lookback"])
        train_seq = subset_sequences(seq, "train")
        val_seq = subset_sequences(seq, "validation")
        if len(train_seq["X"]) == 0 or len(val_seq["X"]) == 0:
            continue
        model, history, best_val, best_epoch = train_one_config(train_seq, val_seq, len(feature_cols), config)
        val_pred_scaled, val_pred_raw = predict(model, val_seq, scaler_df)
        val_scores_by_target = []
        for target_idx, commodity in enumerate(COMMODITIES):
            val_scores_by_target.append(metrics(val_seq["y_raw"][:, target_idx], val_pred_raw[:, target_idx]))
        macro_val = metrics(val_seq["y_raw"].reshape(-1), val_pred_raw.reshape(-1))
        record = {
            **config,
            "config_id": idx,
            "train_sequences": len(train_seq["X"]),
            "validation_sequences": len(val_seq["X"]),
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "validation_MAE": macro_val["MAE"],
            "validation_RMSE": macro_val["RMSE"],
            "validation_MAPE": macro_val["MAPE"],
        }
        for target_idx, commodity in enumerate(COMMODITIES):
            record[f"{commodity}_validation_MAE"] = val_scores_by_target[target_idx]["MAE"]
            record[f"{commodity}_validation_RMSE"] = val_scores_by_target[target_idx]["RMSE"]
            record[f"{commodity}_validation_MAPE"] = val_scores_by_target[target_idx]["MAPE"]
        tuning_records.append(record)
        print(
            f"Config {idx}/{len(grid)} lookback={config['lookback']} hidden={config['hidden_size']} "
            f"layers={config['num_layers']} lr={config['lr']} val_RMSE={macro_val['RMSE']:.4f}"
        )
        if best is None or (macro_val["RMSE"], macro_val["MAE"]) < (best["validation_RMSE"], best["validation_MAE"]):
            best = record
            best_model = model
            best_history = history
            best_sequences = seq

    if best_model is None:
        raise RuntimeError("No valid LSTM configuration was trained.")

    tuning_df = pd.DataFrame(tuning_records)
    tuning_df.to_csv(OUT_DIR / "lstm_tuning_results.csv", index=False)

    test_seq = subset_sequences(best_sequences, "test")
    _, test_pred_raw = predict(best_model, test_seq, scaler_df)
    pred_df = make_prediction_frame(test_seq, test_pred_raw)
    pred_df.to_csv(PRED_DIR / "lstm_test_predictions.csv", index=False)
    for commodity in COMMODITIES:
        pred_df[pred_df["commodity"].eq(commodity)].to_csv(PRED_DIR / f"{commodity}_test_predictions.csv", index=False)

    metrics_rows = []
    for idx, commodity in enumerate(COMMODITIES):
        score = metrics(test_seq["y_raw"][:, idx], test_pred_raw[:, idx])
        metrics_rows.append(
            {
                "commodity": commodity,
                "target_column": TARGETS[idx],
                "MAE": score["MAE"],
                "RMSE": score["RMSE"],
                "MAPE": score["MAPE"],
                "test_rows": len(test_seq["dates"]),
                "test_start": str(test_seq["dates"][0]),
                "test_end": str(test_seq["dates"][-1]),
            }
        )
    overall = metrics(test_seq["y_raw"].reshape(-1), test_pred_raw.reshape(-1))
    metrics_rows.append(
        {
            "commodity": "overall_macro",
            "target_column": "all_targets",
            "MAE": overall["MAE"],
            "RMSE": overall["RMSE"],
            "MAPE": overall["MAPE"],
            "test_rows": len(test_seq["dates"]) * len(TARGETS),
            "test_start": str(test_seq["dates"][0]),
            "test_end": str(test_seq["dates"][-1]),
        }
    )
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUT_DIR / "lstm_metrics.csv", index=False)

    checkpoint = {
        "model_state_dict": best_model.state_dict(),
        "input_size": len(feature_cols),
        "feature_columns": feature_cols,
        "target_columns": TARGETS,
        "scaled_target_columns": SCALED_TARGETS,
        "best_config": best,
        "pytorch_version": torch.__version__,
    }
    torch.save(checkpoint, MODEL_DIR / "lstm_best_model.pt")
    with open(MODEL_DIR / "lstm_model_config.json", "w", encoding="utf-8") as f:
        json.dump({k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, np.integer) else v) for k, v in best.items()}, f, indent=2)

    best_history.to_csv(HISTORY_DIR / "lstm_best_training_history.csv", index=False)
    pd.Series(feature_cols, name="feature").to_csv(OUT_DIR / "lstm_feature_columns.csv", index=False)

    plot_training_history(best_history)
    plot_predictions(pred_df)

    sequence_summary = {
        "lookback": int(best["lookback"]),
        "train_sequences": int(best["train_sequences"]),
        "validation_sequences": int(best["validation_sequences"]),
        "test_sequences": int(len(test_seq["X"])),
    }
    write_report(best, best_history, tuning_df, metrics_df, feature_cols, sequence_summary)

    validation = {
        "prediction_rows": int(len(pred_df)),
        "metrics_rows": int(len(metrics_df)),
        "missing_predictions": int(pred_df.isna().sum().sum()),
        "nonfinite_predictions": int(np.isinf(pred_df.select_dtypes(include=[np.number]).to_numpy()).sum()),
        "model_saved": (MODEL_DIR / "lstm_best_model.pt").exists(),
        "plots_saved": len(list(PLOT_DIR.glob("*.png"))),
        "best_config_id": int(best["config_id"]),
    }
    (OUT_DIR / "lstm_validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")

    print("LSTM training complete.")
    print(metrics_df.to_string(index=False))
    print(validation)


if __name__ == "__main__":
    main()
