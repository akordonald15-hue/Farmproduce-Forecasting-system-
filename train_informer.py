import itertools
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


INFORMER_REPO = Path("external") / "Informer2020"
sys.path.insert(0, str(INFORMER_REPO.resolve()))
from models.model import Informer  # noqa: E402


DATA_PATH = Path("informer_dataset.csv")
SCALER_PATH = Path("outputs") / "feature_engineering" / "scaling_parameters.csv"
OUT_DIR = Path("outputs") / "informer"
MODEL_DIR = OUT_DIR / "models"
PLOT_DIR = OUT_DIR / "plots"
PRED_DIR = OUT_DIR / "predictions"
HISTORY_DIR = OUT_DIR / "history"
REPORT_PATH = Path("informer_report.md")

TARGETS = ["maize", "onions", "tomatoes"]
TARGET_RAW_COLS = [f"target_price_ngn_{c}" for c in TARGETS]
TARGET_SCALED_COLS = [f"target_price_scaled_{c}" for c in TARGETS]
PRED_LEN = 1


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def ensure_dirs():
    for path in [OUT_DIR, MODEL_DIR, PLOT_DIR, PRED_DIR, HISTORY_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - actual
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE": float(np.mean(np.abs(err / actual)) * 100),
    }


def build_wide_frame(panel: pd.DataFrame) -> pd.DataFrame:
    base_cols = [
        "date",
        "split",
        "year",
        "month",
        "quarter",
        "time_idx",
        "month_sin",
        "month_cos",
        "quarter_sin",
        "quarter_cos",
        "rainy_season_indicator",
        "planting_season_indicator",
        "harvest_season_indicator",
        "is_start_of_year",
        "is_end_of_year",
    ]
    shared_scaled = [
        c
        for c in panel.columns
        if c.startswith("scaled_")
        and not c.startswith("scaled_target_")
    ]
    shared_cols = base_cols + shared_scaled
    wide = panel[shared_cols].drop_duplicates("date").copy()

    raw = panel.pivot(index="date", columns="commodity", values="target_price_ngn")
    raw.columns = [f"target_price_ngn_{c}" for c in raw.columns]
    scaled = panel.pivot(index="date", columns="commodity", values="target_price_scaled")
    scaled.columns = [f"target_price_scaled_{c}" for c in scaled.columns]

    history_cols = [
        c
        for c in panel.columns
        if c.startswith("scaled_target_")
        and c != "scaled_target_price"
    ]
    history_frames = []
    for col in history_cols:
        piv = panel.pivot(index="date", columns="commodity", values=col)
        piv.columns = [f"{col}_{commodity}" for commodity in piv.columns]
        history_frames.append(piv)

    wide = wide.merge(raw.reset_index(), on="date", how="left")
    wide = wide.merge(scaled.reset_index(), on="date", how="left")
    for hist in history_frames:
        wide = wide.merge(hist.reset_index(), on="date", how="left")
    wide["date"] = pd.to_datetime(wide["date"])
    return wide.sort_values("date").reset_index(drop=True)


def select_feature_columns(wide: pd.DataFrame) -> list[str]:
    cols = []
    cols.extend(TARGET_SCALED_COLS)
    cols.extend(["month_sin", "month_cos", "quarter_sin", "quarter_cos"])
    cols.extend(
        [
            "rainy_season_indicator",
            "planting_season_indicator",
            "harvest_season_indicator",
            "is_start_of_year",
            "is_end_of_year",
        ]
    )
    # Keep shared covariates compact and relevant.
    preferred_shared = [
        "scaled_time_idx",
        "scaled_avg_temperature_c",
        "scaled_rainfall_mm",
        "scaled_relative_humidity_pct",
        "scaled_inflation_yoy_pct",
        "scaled_food_inflation_yoy_pct",
        "scaled_usd_ngn_official_avg_rate",
        "scaled_pms_petrol_price_ngn_per_litre",
        "scaled_worldbank_food_price_index",
        "scaled_avg_temperature_c_lag_1",
        "scaled_rainfall_mm_lag_1",
        "scaled_relative_humidity_pct_lag_1",
        "scaled_inflation_yoy_pct_lag_1",
        "scaled_food_inflation_yoy_pct_lag_1",
        "scaled_usd_ngn_official_avg_rate_lag_1",
        "scaled_pms_petrol_price_ngn_per_litre_lag_1",
        "scaled_worldbank_food_price_index_lag_1",
    ]
    cols.extend([c for c in preferred_shared if c in wide.columns])
    # Include most compact target-history fields from the Informer dataset.
    for suffix in ["target_lag_1", "target_lag_3", "target_rolling_mean_3", "target_momentum_3m"]:
        for commodity in TARGETS:
            col = f"scaled_{suffix}_{commodity}"
            if col in wide.columns:
                cols.append(col)
    # Preserve order and uniqueness.
    seen = set()
    return [c for c in cols if not (c in seen or seen.add(c))]


def make_time_marks(wide: pd.DataFrame) -> np.ndarray:
    # Informer2020 with embed='timeF', freq='m' expects one numeric time feature.
    # Use month on a smooth 0-1 scale.
    return ((wide["month"].to_numpy(dtype=np.float32) - 1.0) / 11.0).reshape(-1, 1)


def make_sequences(wide: pd.DataFrame, feature_cols: list[str], seq_len: int, label_len: int):
    values = wide[feature_cols].to_numpy(dtype=np.float32)
    marks = make_time_marks(wide).astype(np.float32)
    y_scaled = wide[TARGET_SCALED_COLS].to_numpy(dtype=np.float32)
    y_raw = wide[TARGET_RAW_COLS].to_numpy(dtype=np.float32)
    target_indices = [feature_cols.index(c) for c in TARGET_SCALED_COLS]

    x_enc, x_mark_enc, x_dec, x_mark_dec, y, y_raw_out, dates, splits = [], [], [], [], [], [], [], []
    for i in range(seq_len, len(wide)):
        enc_start = i - seq_len
        dec_start = i - label_len
        enc = values[enc_start:i].copy()
        dec_hist = values[dec_start:i].copy()
        dec_future = values[i : i + 1].copy()
        dec_future[:, target_indices] = 0.0
        dec = np.concatenate([dec_hist, dec_future], axis=0)

        mark_enc = marks[enc_start:i].copy()
        mark_dec = marks[dec_start : i + 1].copy()

        x_enc.append(enc)
        x_mark_enc.append(mark_enc)
        x_dec.append(dec)
        x_mark_dec.append(mark_dec)
        y.append(y_scaled[i : i + 1])
        y_raw_out.append(y_raw[i : i + 1])
        dates.append(wide.loc[i, "date"].strftime("%Y-%m-%d"))
        splits.append(wide.loc[i, "split"])

    return {
        "x_enc": np.asarray(x_enc, dtype=np.float32),
        "x_mark_enc": np.asarray(x_mark_enc, dtype=np.float32),
        "x_dec": np.asarray(x_dec, dtype=np.float32),
        "x_mark_dec": np.asarray(x_mark_dec, dtype=np.float32),
        "y": np.asarray(y, dtype=np.float32),
        "y_raw": np.asarray(y_raw_out, dtype=np.float32),
        "dates": np.asarray(dates),
        "splits": np.asarray(splits),
    }


def subset(seq: dict, split: str):
    mask = seq["splits"] == split
    return {k: v[mask] if isinstance(v, np.ndarray) and len(v) == len(seq["splits"]) else v for k, v in seq.items()}


def make_loader(seq: dict, batch_size: int, shuffle: bool):
    ds = TensorDataset(
        torch.from_numpy(seq["x_enc"]),
        torch.from_numpy(seq["x_mark_enc"]),
        torch.from_numpy(seq["x_dec"]),
        torch.from_numpy(seq["x_mark_dec"]),
        torch.from_numpy(seq["y"]),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def inverse_scaled(y_scaled: np.ndarray, scaler: pd.DataFrame) -> np.ndarray:
    params = scaler.set_index("column")
    source_cols = ["maize_price_ngn", "onions_price_ngn", "tomatoes_price_ngn"]
    out = np.zeros_like(y_scaled, dtype=np.float64)
    for i, col in enumerate(source_cols):
        out[..., i] = y_scaled[..., i] * params.loc[col, "std_train"] + params.loc[col, "mean_train"]
    return out


def build_model(input_size: int, config: dict):
    return Informer(
        enc_in=input_size,
        dec_in=input_size,
        c_out=len(TARGETS),
        seq_len=config["seq_len"],
        label_len=config["label_len"],
        out_len=PRED_LEN,
        factor=config["factor"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        e_layers=config["e_layers"],
        d_layers=config["d_layers"],
        d_ff=config["d_ff"],
        dropout=config["dropout"],
        attn="prob",
        embed="timeF",
        freq="m",
        activation="gelu",
        output_attention=False,
        distil=False,
        mix=True,
        device=torch.device("cpu"),
    )


def run_model(model, seq: dict):
    return model(
        torch.from_numpy(seq["x_enc"]),
        torch.from_numpy(seq["x_mark_enc"]),
        torch.from_numpy(seq["x_dec"]),
        torch.from_numpy(seq["x_mark_dec"]),
    )


def evaluate_loss(model, seq: dict, criterion):
    model.eval()
    with torch.no_grad():
        pred = run_model(model, seq)
        return float(criterion(pred, torch.from_numpy(seq["y"])).item())


def train_config(train_seq, val_seq, input_size: int, config: dict):
    set_seed(42)
    model = build_model(input_size, config)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    loader = make_loader(train_seq, config["batch_size"], shuffle=True)
    best_state = None
    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history = []

    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        losses = []
        for xb, xmb, xd, xmd, yb in loader:
            optimizer.zero_grad()
            pred = model(xb, xmb, xd, xmd)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
        train_loss = float(np.mean(losses))
        val_loss = evaluate_loss(model, val_seq, criterion)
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


def predict_raw(model, seq: dict, scaler: pd.DataFrame):
    model.eval()
    with torch.no_grad():
        pred_scaled = run_model(model, seq).numpy()
    pred_raw = inverse_scaled(pred_scaled, scaler)
    return pred_scaled, np.clip(pred_raw, 0, None)


def prediction_frame(seq: dict, pred_raw: np.ndarray) -> pd.DataFrame:
    rows = []
    actual = seq["y_raw"]
    for i, date in enumerate(seq["dates"]):
        for j, commodity in enumerate(TARGETS):
            a = float(actual[i, 0, j])
            p = float(pred_raw[i, 0, j])
            rows.append(
                {
                    "date": date,
                    "split": seq["splits"][i],
                    "commodity": commodity,
                    "actual": a,
                    "predicted": p,
                    "error": p - a,
                    "absolute_error": abs(p - a),
                    "absolute_percentage_error": abs(p - a) / a * 100,
                }
            )
    return pd.DataFrame(rows)


def plot_predictions(pred_df: pd.DataFrame):
    for commodity in TARGETS:
        sub = pred_df[pred_df["commodity"].eq(commodity)]
        dates = pd.to_datetime(sub["date"])
        plt.figure(figsize=(10, 5))
        plt.plot(dates, sub["actual"], marker="o", linewidth=2, label="Actual")
        plt.plot(dates, sub["predicted"], marker="o", linewidth=2, label="Predicted")
        plt.title(f"Informer Test Forecast: {commodity.title()}")
        plt.xlabel("Date")
        plt.ylabel("Price (NGN)")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOT_DIR / f"{commodity}_actual_vs_predicted.png", dpi=180, bbox_inches="tight")
        plt.close()


def plot_history(history: pd.DataFrame):
    plt.figure(figsize=(9, 5))
    plt.plot(history["epoch"], history["train_loss"], label="Train loss")
    plt.plot(history["epoch"], history["val_loss"], label="Validation loss")
    plt.title("Informer Training History")
    plt.xlabel("Epoch")
    plt.ylabel("MSE loss on scaled targets")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "informer_training_history.png", dpi=180, bbox_inches="tight")
    plt.close()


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


def write_report(best, history, tuning_df, metrics_df, feature_cols, seq_summary):
    report = []
    report.append("# Informer Forecasting Report\n")
    report.append("## Implementation\n")
    report.append("- Used the existing PyTorch implementation from `zhouhaoyi/Informer2020`, downloaded into `external/Informer2020`.")
    report.append("- The model class imported was `models.model.Informer`; the Informer architecture was not implemented from scratch.")
    report.append("- Attention type: ProbSparse attention (`attn='prob'`).\n")
    report.append("## Dataset Preparation\n")
    report.append("- Source dataset: `informer_dataset.csv`.")
    report.append("- The long commodity panel was pivoted into a monthly multivariate sequence with three target outputs: maize, onions, tomatoes.")
    report.append("- Prediction horizon: `1` month.")
    report.append("- Decoder input uses the previous `label_len` months plus known covariates for the prediction month, with target channels zeroed for the prediction step.")
    report.append("- Target row split determines train/validation/test assignment.\n")
    report.append("## Best Hyperparameters\n")
    report.append(markdown_table(pd.DataFrame([best]), index=False))
    report.append(f"\nInput feature count: `{len(feature_cols)}`.")
    report.append(f"Sequence summary: `{seq_summary}`.\n")
    report.append("## Training Process\n")
    report.append("- Optimizer: AdamW.")
    report.append("- Loss: MSE on scaled targets.")
    report.append("- Early stopping monitored validation loss.")
    report.append("- Hyperparameter tuning selected the configuration with the lowest validation RMSE on raw-scale prices.\n")
    report.append("## Tuning Results\n")
    report.append(markdown_table(tuning_df.sort_values("validation_RMSE").round(6), index=False))
    report.append("\n## Best Training History\n")
    report.append(markdown_table(history.tail(15).round(6), index=False))
    report.append("\n## Test Performance\n")
    report.append(markdown_table(metrics_df.round(6), index=False))
    report.append("\n## Strengths\n")
    report.append("- Uses an existing Informer implementation with ProbSparse attention.")
    report.append("- Supports encoder-decoder sequence forecasting with known future calendar/exogenous covariates.")
    report.append("- Multi-output setup lets the model learn shared structure across commodities.\n")
    report.append("## Weaknesses\n")
    report.append("- The dataset is very small for an Informer/Transformer model.")
    report.append("- Prediction horizon is one month; longer horizons should be tested separately.")
    report.append("- Future unknown exogenous variables must be forecast or scenario-supplied for real deployment.")
    report.append("- Results may be unstable because validation/test contain only eight monthly target dates each.\n")
    report.append("## Saved Artifacts\n")
    report.append("- Best model: `outputs/informer/models/informer_best_model.pt`.")
    report.append("- Predictions: `outputs/informer/predictions/informer_test_predictions.csv`.")
    report.append("- Metrics: `outputs/informer/informer_metrics.csv`.")
    report.append("- Plots: `outputs/informer/plots/*`.")
    report.append("- Training history: `outputs/informer/history/informer_best_training_history.csv`.")
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")


def main():
    ensure_dirs()
    set_seed(42)
    panel = pd.read_csv(DATA_PATH)
    scaler = pd.read_csv(SCALER_PATH)
    wide = build_wide_frame(panel)
    feature_cols = select_feature_columns(wide)

    base = {
        "batch_size": 8,
        "max_epochs": 100,
        "patience": 12,
        "min_delta": 1e-5,
        "weight_decay": 1e-4,
        "factor": 3,
        "e_layers": 1,
        "d_layers": 1,
        "dropout": 0.1,
    }
    configs = []
    for seq_len, d_model, n_heads, lr in [
        (6, 16, 2, 0.003),
        (6, 32, 4, 0.003),
        (12, 16, 2, 0.003),
        (12, 32, 4, 0.001),
    ]:
        if d_model % n_heads != 0:
            continue
        cfg = dict(base)
        cfg.update(
            {
                "seq_len": seq_len,
                "label_len": max(2, seq_len // 2),
                "d_model": d_model,
                "n_heads": n_heads,
                "d_ff": d_model * 2,
                "lr": lr,
            }
        )
        configs.append(cfg)

    best = None
    best_model = None
    best_history = None
    best_seq = None
    tuning = []
    for idx, cfg in enumerate(configs, start=1):
        seq = make_sequences(wide, feature_cols, cfg["seq_len"], cfg["label_len"])
        train_seq = subset(seq, "train")
        val_seq = subset(seq, "validation")
        if len(train_seq["x_enc"]) == 0 or len(val_seq["x_enc"]) == 0:
            continue
        model, history, best_val, best_epoch = train_config(train_seq, val_seq, len(feature_cols), cfg)
        _, val_pred = predict_raw(model, val_seq, scaler)
        macro = metrics(val_seq["y_raw"].reshape(-1), val_pred.reshape(-1))
        row = {
            **cfg,
            "config_id": idx,
            "train_sequences": len(train_seq["x_enc"]),
            "validation_sequences": len(val_seq["x_enc"]),
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "validation_MAE": macro["MAE"],
            "validation_RMSE": macro["RMSE"],
            "validation_MAPE": macro["MAPE"],
        }
        for j, commodity in enumerate(TARGETS):
            s = metrics(val_seq["y_raw"][:, 0, j], val_pred[:, 0, j])
            row[f"{commodity}_validation_MAE"] = s["MAE"]
            row[f"{commodity}_validation_RMSE"] = s["RMSE"]
            row[f"{commodity}_validation_MAPE"] = s["MAPE"]
        tuning.append(row)
        print(f"Config {idx}/{len(configs)} seq={cfg['seq_len']} d_model={cfg['d_model']} heads={cfg['n_heads']} lr={cfg['lr']} val_RMSE={macro['RMSE']:.4f}")
        if best is None or (macro["RMSE"], macro["MAE"]) < (best["validation_RMSE"], best["validation_MAE"]):
            best = row
            best_model = model
            best_history = history
            best_seq = seq

    if best_model is None:
        raise RuntimeError("No Informer configuration trained successfully.")

    tuning_df = pd.DataFrame(tuning)
    tuning_df.to_csv(OUT_DIR / "informer_tuning_results.csv", index=False)
    test_seq = subset(best_seq, "test")
    _, test_pred = predict_raw(best_model, test_seq, scaler)
    pred_df = prediction_frame(test_seq, test_pred)
    pred_df.to_csv(PRED_DIR / "informer_test_predictions.csv", index=False)
    for commodity in TARGETS:
        pred_df[pred_df["commodity"].eq(commodity)].to_csv(PRED_DIR / f"{commodity}_test_predictions.csv", index=False)

    metrics_rows = []
    for j, commodity in enumerate(TARGETS):
        s = metrics(test_seq["y_raw"][:, 0, j], test_pred[:, 0, j])
        metrics_rows.append(
            {
                "commodity": commodity,
                "MAE": s["MAE"],
                "RMSE": s["RMSE"],
                "MAPE": s["MAPE"],
                "test_rows": len(test_seq["dates"]),
                "test_start": str(test_seq["dates"][0]),
                "test_end": str(test_seq["dates"][-1]),
            }
        )
    overall = metrics(test_seq["y_raw"].reshape(-1), test_pred.reshape(-1))
    metrics_rows.append(
        {
            "commodity": "overall_macro",
            "MAE": overall["MAE"],
            "RMSE": overall["RMSE"],
            "MAPE": overall["MAPE"],
            "test_rows": len(test_seq["dates"]) * len(TARGETS),
            "test_start": str(test_seq["dates"][0]),
            "test_end": str(test_seq["dates"][-1]),
        }
    )
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(OUT_DIR / "informer_metrics.csv", index=False)

    checkpoint = {
        "model_state_dict": best_model.state_dict(),
        "feature_columns": feature_cols,
        "target_columns": TARGETS,
        "best_config": best,
        "implementation": "external/Informer2020 models.model.Informer",
    }
    torch.save(checkpoint, MODEL_DIR / "informer_best_model.pt")
    (MODEL_DIR / "informer_model_config.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    best_history.to_csv(HISTORY_DIR / "informer_best_training_history.csv", index=False)
    pd.Series(feature_cols, name="feature").to_csv(OUT_DIR / "informer_feature_columns.csv", index=False)

    plot_history(best_history)
    plot_predictions(pred_df)

    seq_summary = {
        "seq_len": int(best["seq_len"]),
        "label_len": int(best["label_len"]),
        "pred_len": PRED_LEN,
        "train_sequences": int(best["train_sequences"]),
        "validation_sequences": int(best["validation_sequences"]),
        "test_sequences": int(len(test_seq["x_enc"])),
    }
    write_report(best, best_history, tuning_df, metrics_df, feature_cols, seq_summary)

    validation = {
        "prediction_rows": int(len(pred_df)),
        "metrics_rows": int(len(metrics_df)),
        "missing_predictions": int(pred_df.isna().sum().sum()),
        "nonfinite_predictions": int(np.isinf(pred_df.select_dtypes(include=[np.number]).to_numpy()).sum()),
        "model_saved": (MODEL_DIR / "informer_best_model.pt").exists(),
        "plots_saved": len(list(PLOT_DIR.glob("*.png"))),
        "best_config_id": int(best["config_id"]),
    }
    (OUT_DIR / "informer_validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print("Informer training complete.")
    print(metrics_df.to_string(index=False))
    print(validation)


if __name__ == "__main__":
    main()
