#!/usr/bin/env python3

import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


# ==========================
# USER SETTINGS
# ==========================

MODE = "WT_embedddings_gate"


log_file = "/dapustor/nilufer/ProteinMPNN/training/2_to_Many_Gate_WT_bn001/run_logs/proteinmpnn_flip2_Gate_WT_bn001_20260709_123156.log"

# MODE = "attn_pool_gate_lr_5e-3_no_scheduler"


# log_file = "/dapustor/nilufer/ProteinMPNN/training/2_to_Many_FiLM_attn_pool_1_lr_5e-3_bn001/run_logs/proteinmpnn_flip2_FiLM_attn_pool_1_lr_5e-3_bn001_20260706_162455.log"

output_dir = Path(
    f"/dapustor/nilufer/ProteinMPNN/flip2_data/FiLM_gate_analysis/{MODE}"
)
output_dir.mkdir(parents=True, exist_ok=True)

# Tick intervals
RAW_TICK_INTERVAL = 0.1
SIGMOID_TICK_INTERVAL = 0.01

# Optional fixed y-axis limits.
# Set to None if you want automatic limits.
RAW_YLIM = None
SIGMOID_YLIM = None

# Examples for fixed comparison across runs:
# RAW_YLIM = (-2.05, -0.95)
# SIGMOID_YLIM = (0.10, 0.30)


# ==========================
# PARSE FiLM GATE LINES
# ==========================

gate_pattern = re.compile(
    r"FiLM gate \| "
    r"epoch=(\d+) \| "
    r"step=(\d+)/(\d+) \| "
    r"global_step=(\d+) \| "
    r"raw=([-0-9.eE]+) \| "
    r"sigmoid=([-0-9.eE]+)"
)

rows = []

with open(log_file, "r", encoding="utf-8") as f:
    for line in f:
        m = gate_pattern.search(line)
        if m:
            rows.append({
                "epoch": int(m.group(1)),
                "step": int(m.group(2)),
                "steps_per_epoch": int(m.group(3)),
                "global_step": int(m.group(4)),
                "raw": float(m.group(5)),
                "sigmoid": float(m.group(6)),
            })

df = pd.DataFrame(rows)

if df.empty:
    raise ValueError("No FiLM gate lines found in log file.")

df = df.drop_duplicates(subset=["global_step"]).sort_values("global_step")

step_csv = output_dir / "film_gate_per_step.csv"
df.to_csv(step_csv, index=False)


# ==========================
# PER-EPOCH DATA
# ==========================

epoch_df = (
    df.sort_values("global_step")
      .groupby("epoch", as_index=False)
      .tail(1)
      .sort_values("epoch")
)

epoch_csv = output_dir / "film_gate_per_epoch.csv"
epoch_df.to_csv(epoch_csv, index=False)


# ==========================
# HELPER FUNCTIONS
# ==========================

def format_axis(ax, tick_interval=None, ylim=None):
    if tick_interval is not None:
        ax.yaxis.set_major_locator(MultipleLocator(tick_interval))

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.grid(alpha=0.3)


# ==========================
# PLOT 1: RAW PER OPTIMIZER STEP
# ==========================

plt.figure(figsize=(10, 5))
plt.plot(df["global_step"], df["raw"])

ax = plt.gca()
format_axis(ax, RAW_TICK_INTERVAL, RAW_YLIM)

plt.xlabel("Global optimizer step")
plt.ylabel("Raw FiLM gate")
plt.title(f"FiLM Gate Raw Value per Optimizer Step - {MODE}")
plt.tight_layout()
plt.savefig(output_dir / "film_gate_raw_per_step.png", dpi=300)
plt.close()


# ==========================
# PLOT 2: SIGMOID PER OPTIMIZER STEP
# ==========================

plt.figure(figsize=(10, 5))
plt.plot(df["global_step"], df["sigmoid"])

ax = plt.gca()
format_axis(ax, SIGMOID_TICK_INTERVAL, SIGMOID_YLIM)

plt.xlabel("Global optimizer step")
plt.ylabel("Sigmoid(FiLM gate)")
plt.title(f"Effective FiLM Gate per Optimizer Step - {MODE}")
plt.tight_layout()
plt.savefig(output_dir / "film_gate_sigmoid_per_step.png", dpi=300)
plt.close()


# ==========================
# PLOT 3: RAW PER EPOCH
# ==========================

plt.figure(figsize=(8, 5))
plt.plot(epoch_df["epoch"], epoch_df["raw"], marker="o")

ax = plt.gca()
format_axis(ax, RAW_TICK_INTERVAL, RAW_YLIM)

plt.xlabel("Epoch")
plt.ylabel("Raw FiLM gate")
plt.title(f"FiLM Gate Raw Value per Epoch - {MODE}")
plt.tight_layout()
plt.savefig(output_dir / "film_gate_raw_per_epoch.png", dpi=300)
plt.close()


# ==========================
# PLOT 4: SIGMOID PER EPOCH
# ==========================

plt.figure(figsize=(8, 5))
plt.plot(epoch_df["epoch"], epoch_df["sigmoid"], marker="o")

ax = plt.gca()
format_axis(ax, SIGMOID_TICK_INTERVAL, SIGMOID_YLIM)

plt.xlabel("Epoch")
plt.ylabel("Sigmoid(FiLM gate)")
plt.title(f"Effective FiLM Gate per Epoch - {MODE}")
plt.tight_layout()
plt.savefig(output_dir / "film_gate_sigmoid_per_epoch.png", dpi=300)
plt.close()


# ==========================
# PLOT 5: COMBINED PER EPOCH
# ==========================

fig, ax1 = plt.subplots(figsize=(9, 5))

ax1.plot(epoch_df["epoch"], epoch_df["raw"], marker="o", label="Raw gate")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Raw gate")
format_axis(ax1, RAW_TICK_INTERVAL, RAW_YLIM)

ax2 = ax1.twinx()
ax2.plot(
    epoch_df["epoch"],
    epoch_df["sigmoid"],
    marker="s",
    linestyle="--",
    label="Sigmoid gate",
)
ax2.set_ylabel("Sigmoid(gate)")
ax2.yaxis.set_major_locator(MultipleLocator(SIGMOID_TICK_INTERVAL))

if SIGMOID_YLIM is not None:
    ax2.set_ylim(*SIGMOID_YLIM)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(lines1 + lines2, labels1 + labels2)

plt.title(f"FiLM Gate Evolution per Epoch - {MODE}")
plt.tight_layout()
plt.savefig(output_dir / "film_gate_combined_per_epoch.png", dpi=300)
plt.close()


# ==========================
# SUMMARY
# ==========================

print(f"Saved per-step CSV: {step_csv}")
print(f"Saved per-epoch CSV: {epoch_csv}")
print(f"Saved plots to: {output_dir}")

print("\nInitial gate:")
print(df.iloc[0][["epoch", "global_step", "raw", "sigmoid"]])

print("\nFinal gate:")
print(df.iloc[-1][["epoch", "global_step", "raw", "sigmoid"]])

print("\nTotal change:")
print(f"Raw change     = {df['raw'].iloc[-1] - df['raw'].iloc[0]:.10f}")
print(f"Sigmoid change = {df['sigmoid'].iloc[-1] - df['sigmoid'].iloc[0]:.10f}")