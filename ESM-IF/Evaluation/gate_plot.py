import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


# ============================================================
# CONFIG
# ============================================================

log_file = Path(
    "/home/proif/nilufer/ESM_IF/logs/Amylase/train_WT_neg_FiLM_20260816_192807.log"
)

MODE = "FiLM_gate_WT_neg"

output_dir = log_file.parent / "film_gate_plots"
output_dir.mkdir(parents=True, exist_ok=True)


# Tick intervals
RAW_TICK_INTERVAL = 0.1
SIGMOID_TICK_INTERVAL = 0.01

# Optional fixed y-axis limits.
# Set to None if you want automatic limits.
RAW_YLIM = None
SIGMOID_YLIM = None


# ============================================================
# PARSE LOG
# ============================================================

epoch_data = []

current_epoch = None

with open(log_file, "r") as f:
    for line in f:

        # ----------------------------------------------------
        # Find epoch
        # ----------------------------------------------------
        epoch_match = re.search(
            r"Epoch\s+(\d+)\s+\|",
            line
        )

        if epoch_match:
            current_epoch = int(epoch_match.group(1))

        # ----------------------------------------------------
        # Find FiLM gate values
        # ----------------------------------------------------
        film_match = re.search(
            r"\[FiLM\]\s+"
            r"gate_raw=([+-]?\d*\.?\d+)\s+\|\s+"
            r"gate_sigmoid=([+-]?\d*\.?\d+)",
            line
        )

        if film_match and current_epoch is not None:

            raw_gate = float(film_match.group(1))
            sigmoid_gate = float(film_match.group(2))

            epoch_data.append({
                "epoch": current_epoch,
                "raw": raw_gate,
                "sigmoid": sigmoid_gate,
            })


# ============================================================
# DATAFRAME
# ============================================================

epoch_df = pd.DataFrame(epoch_data)

if epoch_df.empty:
    raise RuntimeError(
        "No FiLM gate values were found in the log file."
    )

# In case the log contains duplicate entries for an epoch,
# keep the last FiLM value recorded for that epoch.
epoch_df = (
    epoch_df
    .sort_values("epoch")
    .drop_duplicates("epoch", keep="last")
    .reset_index(drop=True)
)

print("\nParsed FiLM gate values:")
print(epoch_df.to_string(index=False))


# ============================================================
# SAVE CSV
# ============================================================

epoch_csv = output_dir / "film_gate_per_epoch.csv"

epoch_df.to_csv(
    epoch_csv,
    index=False
)


# ============================================================
# COMBINED PER-EPOCH PLOT
# ============================================================

fig, ax1 = plt.subplots(figsize=(9, 5))

# ------------------------------------------------------------
# Raw gate
# ------------------------------------------------------------

ax1.plot(
    epoch_df["epoch"],
    epoch_df["raw"],
    marker="o",
    label="Raw gate",
)

ax1.set_xlabel("Epoch")
ax1.set_ylabel("Raw gate")

ax1.yaxis.set_major_locator(
    MultipleLocator(RAW_TICK_INTERVAL)
)

if RAW_YLIM is not None:
    ax1.set_ylim(*RAW_YLIM)


# ------------------------------------------------------------
# Sigmoid gate
# ------------------------------------------------------------

ax2 = ax1.twinx()

ax2.plot(
    epoch_df["epoch"],
    epoch_df["sigmoid"],
    marker="s",
    linestyle="--",
    label="Sigmoid gate",
)

ax2.set_ylabel("Sigmoid(gate)")

ax2.yaxis.set_major_locator(
    MultipleLocator(SIGMOID_TICK_INTERVAL)
)

if SIGMOID_YLIM is not None:
    ax2.set_ylim(*SIGMOID_YLIM)


# ------------------------------------------------------------
# Combined legend
# ------------------------------------------------------------

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="best",
)


# ------------------------------------------------------------
# Formatting
# ------------------------------------------------------------

ax1.grid(True, alpha=0.3)

plt.title(f"FiLM Gate Evolution per Epoch - {MODE}")
plt.tight_layout()

plot_path = output_dir / "film_gate_combined_per_epoch.png"

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# SUMMARY
# ============================================================

print("\n========================================")
print("FiLM Gate Plot Summary")
print("========================================")

print(f"Saved CSV : {epoch_csv}")
print(f"Saved plot: {plot_path}")

print("\nInitial gate:")
print(
    epoch_df.iloc[0][
        ["epoch", "raw", "sigmoid"]
    ]
)

print("\nFinal gate:")
print(
    epoch_df.iloc[-1][
        ["epoch", "raw", "sigmoid"]
    ]
)