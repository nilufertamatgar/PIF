#!/usr/bin/env python3
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


LOG_FILE = Path(
    "/home/proif/nilufer/ESM_IF/logs/Amylase/train_Act_neg_FiLM_1e-5_20260819_193613.log"
)

OUT_DIR = Path("/home/proif/nilufer/ESM_IF/Amylase/Act_neg_FiLM_1e-5/train_plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "Act_neg_FiLM_1e-5"
LOSS = "Mask-SPPO"


def parse_metrics(line):
    # strip leading [..] tags so the first key=value parses cleanly
    line = re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", line.strip())

    metrics = {}
    for part in line.split("|"):
        part = part.strip()
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        key, value = key.strip(), value.strip()
        try:
            metrics[key] = float(value)
        except ValueError:
            metrics[key] = value
    return metrics


def parse_log_file(log_file):
    train_rows = []
    val_rows = []

    # Train and val use the SAME metric names, so they're told apart by prefix.
    # The per-batch pattern is matched first and skipped.
    re_batch = re.compile(r"\[Train\]\[Epoch \d+\]\[Batch \d+\]")
    re_train = re.compile(r"\[Train Epoch (\d+)\]")
    re_val = re.compile(r"\[Val Epoch (\d+)\]")

    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            if re_batch.search(line):
                continue

            m = re_train.search(line)
            if m:
                metrics = parse_metrics(line)
                metrics["epoch"] = int(m.group(1))
                train_rows.append(metrics)
                continue

            m = re_val.search(line)
            if m:
                metrics = parse_metrics(line)
                metrics["epoch"] = int(m.group(1))
                val_rows.append(metrics)

    train_df = pd.DataFrame(train_rows).sort_values("epoch") if train_rows else pd.DataFrame()
    val_df = pd.DataFrame(val_rows).sort_values("epoch") if val_rows else pd.DataFrame()

    return train_df, val_df


def plot_metrics(df, x_col, y_cols, labels, title, ylabel, save_path,
                 y_min=None, y_max=None, y_tick_interval=None):
    plt.figure(figsize=(9, 5))

    plotted = False
    for y_col, label in zip(y_cols, labels):
        if not df.empty and y_col in df.columns:
            sub = df[[x_col, y_col]].dropna()
            plt.plot(sub[x_col], sub[y_col], marker="o",
                     linewidth=2, markersize=4, label=label)
            plotted = True

    if not plotted:
        print(f"Skipping {title}: no matching columns found.")
        plt.close()
        return

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)

    if y_min is not None and y_max is not None:
        plt.ylim(y_min, y_max)
    if y_tick_interval is not None:
        plt.gca().yaxis.set_major_locator(MultipleLocator(y_tick_interval))

    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Saved plot: {save_path}")


train_df, val_df = parse_log_file(LOG_FILE)

train_csv = OUT_DIR / "parsed_train_metrics.csv"
val_csv = OUT_DIR / "parsed_val_metrics.csv"

train_df.to_csv(train_csv, index=False)
val_df.to_csv(val_csv, index=False)

print(f"Parsed train metrics: {len(train_df)} epochs")
print(f"Parsed val metrics: {len(val_df)} epochs")
print(f"Saved parsed train CSV: {train_csv}")
print(f"Saved parsed val CSV: {val_csv}")


# -------------------------
# Axis settings
# -------------------------
ACC_Y_MIN = 0.3
ACC_Y_MAX = 1.0
ACC_TICK = 0.05

LOSS_Y_MIN = None
LOSS_Y_MAX = None
LOSS_TICK = 0.01


# -------------------------
# Plot 1: Mask-SPPO Loss
# -------------------------
# Train and val both log 'avg_sppo_loss', so rename before merging.
loss_df = train_df[["epoch", "avg_sppo_loss"]].copy() if "avg_sppo_loss" in train_df.columns else pd.DataFrame()

if not val_df.empty and "avg_sppo_loss" in val_df.columns and not loss_df.empty:
    v = val_df[["epoch", "avg_sppo_loss"]].rename(
        columns={"avg_sppo_loss": "val_avg_sppo_loss"}
    )
    loss_df = loss_df.merge(v, on="epoch", how="outer").sort_values("epoch")

plot_metrics(
    df=loss_df,
    x_col="epoch",
    y_cols=["avg_sppo_loss", "val_avg_sppo_loss"],
    labels=[f"Train {LOSS} loss", f"Validation {LOSS} loss"],
    title=f"Train vs Validation {LOSS} Loss",
    ylabel=f"{LOSS} Loss",
    save_path=OUT_DIR / "loss_across_epochs.png",
    y_min=LOSS_Y_MIN,
    y_max=LOSS_Y_MAX,
    y_tick_interval=LOSS_TICK,
)


# -------------------------
# Plot 2: Train Full Accuracy
# -------------------------
plot_metrics(
    df=train_df,
    x_col="epoch",
    y_cols=["policy_full_acc", "ref_full_acc"],
    labels=[f"{MODEL_NAME} full acc", "Reference full acc"],
    title="Train Full Accuracy",
    ylabel="Accuracy",
    save_path=OUT_DIR / "train_full_accuracy.png",
    y_min=ACC_Y_MIN, y_max=ACC_Y_MAX, y_tick_interval=ACC_TICK,
)


# -------------------------
# Plot 3: Validation Full Accuracy
# -------------------------
plot_metrics(
    df=val_df,
    x_col="epoch",
    y_cols=["policy_full_acc", "ref_full_acc"],
    labels=[f"{MODEL_NAME} full acc", "Reference full acc"],
    title="Validation Full Accuracy",
    ylabel="Accuracy",
    save_path=OUT_DIR / "validation_full_accuracy.png",
    y_min=ACC_Y_MIN, y_max=ACC_Y_MAX, y_tick_interval=ACC_TICK,
)


# -------------------------
# Plot 4: Train Critical Accuracy
# -------------------------
plot_metrics(
    df=train_df,
    x_col="epoch",
    y_cols=["policy_critical_acc", "ref_critical_acc"],
    labels=[f"{MODEL_NAME} critical acc", "Reference critical acc"],
    title="Train Critical Accuracy",
    ylabel="Accuracy",
    save_path=OUT_DIR / "train_critical_accuracy.png",
    y_min=ACC_Y_MIN, y_max=ACC_Y_MAX, y_tick_interval=ACC_TICK,
)


# -------------------------
# Plot 5: Validation Critical Accuracy
# -------------------------
plot_metrics(
    df=val_df,
    x_col="epoch",
    y_cols=["policy_critical_acc", "ref_critical_acc"],
    labels=[f"{MODEL_NAME} critical acc", "Reference critical acc"],
    title="Validation Critical Accuracy",
    ylabel="Accuracy",
    save_path=OUT_DIR / "validation_critical_accuracy.png",
    y_min=ACC_Y_MIN, y_max=ACC_Y_MAX, y_tick_interval=ACC_TICK,
)