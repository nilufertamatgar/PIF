#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from pathlib import Path
from scipy.stats import gaussian_kde

# ============================================================
# USER SETTINGS
# ============================================================

datasets = [
    {
        "name":             "Amylase",
        "active_threshold": 0.155,
        "base_csv":         "/home/proif/nilufer/ESM_IF/Amylase/Baseline/test/chain_A/1UA7_A_scores.csv",
        "ft_csv":           "/home/proif/nilufer/ESM_IF/Amylase/CPO_two_to_many/test/chain_A/1UA7_A_scores.csv",
        "ground_truth_csv": "/home/proif/nilufer/ProteinMPNN/Amylase/csvs/base_two_to_many.csv",
    },
    {
        "name":             "IRED",
        "active_threshold": -0.0015,
        "base_csv":         "/home/proif/nilufer/ESM_IF/IRED/Baseline/test/chain_B/5OCM_chain_B_B_scores.csv",
        "ft_csv":           "/home/proif/nilufer/ESM_IF/IRED/FiLM_5e-7/test/chain_B/5OCM_chain_B_B_scores.csv",
        "ground_truth_csv": "/home/proif/nilufer/ProteinMPNN/IRED/csvs/imine_reductase_two_to_many.csv",
    },
    {
        "name":             "TrpB",
        "active_threshold": 1.0,
        "base_csv":         "/home/proif/nilufer/ESM_IF/Trbp/Baseline/test/chain_A/8VHH_A_scores.csv",
        "ft_csv":           "/home/proif/nilufer/ESM_IF/Trbp/FiLM_Act_neg_1e-6/test/chain_A/8VHH_A_scores.csv",
        "ground_truth_csv": "/home/proif/nilufer/ProteinMPNN/Trbp/csvs/base_two_to_many.csv",
    },
    {
        "name":             "NucB",
        "active_threshold": 1.0,
        "base_csv":         "/home/proif/nilufer/ESM_IF/NuCB/Baseline/test/chain_A/5OMT_A_scores.csv",
        "ft_csv":           "/home/proif/nilufer/ESM_IF/NuCB/Case_3_lm_1_last/test/chain_A/5OMT_A_scores.csv",
        "ground_truth_csv": "/home/proif/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv",
    },
]

output_path = Path("/home/proif/nilufer/ESM_IF/PLOTS/discrimination_violin_2x2.png")

# ============================================================
# COLORS
# ============================================================

COLOR_NEG = "#1a5f9e"
COLOR_POS = "#c45e1a"

VIOLIN_WIDTH  = 0.18
INNER_SPACING = 0.25

# ============================================================
# LOADING
# ============================================================

def parse_seqid(seqid):
    s = str(seqid).strip()
    if "_target_" not in s:
        return s, np.nan
    head, tgt = s.rsplit("_target_", 1)
    try:
        return head, float(tgt)
    except ValueError:
        return head, np.nan


def load_ground_truth(csv_path, split="test"):
    df = pd.read_csv(csv_path)
    df["target"] = df["target"].astype(float)
    if "set" in df.columns:
        df = df[df["set"].astype(str).str.lower() == split]
    elif "split" in df.columns:
        df = df[df["split"].astype(str).str.lower() == split]
    return df[["target"]].drop_duplicates("target")


def load_esm_scores(score_csv, ground_truth_csv, model_name, split="test"):
    df            = pd.read_csv(score_csv)
    parsed        = df["seqid"].apply(parse_seqid)
    df["seq_key"] = [p[0] for p in parsed]
    df["target"]  = [p[1] for p in parsed]
    df["nll"]     = -df["log_likelihood"].astype(float)
    df["model"]   = model_name
    df = df.dropna(subset=["target"])
    df = df.drop_duplicates("seq_key", keep="first")

    truth_df = load_ground_truth(ground_truth_csv, split=split)
    df = df[df["target"].isin(truth_df["target"])]

    print(f"  [{model_name}] {len(df)} sequences loaded")
    return df[["model", "seq_key", "target", "nll"]]


def load_dataset(dataset):
    threshold = dataset["active_threshold"]
    name      = dataset["name"]
    print(f"\n[{name}]")

    base_df = load_esm_scores(
        dataset["base_csv"],
        dataset["ground_truth_csv"],
        model_name="Base",
    )
    ft_df = load_esm_scores(
        dataset["ft_csv"],
        dataset["ground_truth_csv"],
        model_name="Finetuned",
    )

    base_df["positive"] = base_df["target"] > threshold
    ft_df["positive"]   = ft_df["target"]   > threshold

    print(f"  Base  pos={base_df['positive'].sum()}  neg={(~base_df['positive']).sum()}")
    print(f"  FT    pos={ft_df['positive'].sum()}   neg={(~ft_df['positive']).sum()}")

    return base_df, ft_df

# ============================================================
# MEDIAN DIFFERENCE
# ============================================================

def compute_median_diff(neg_scores, pos_scores):
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return np.nan
    return float(np.median(neg_scores) - np.median(pos_scores))

# ============================================================
# VIOLIN HELPER
# ============================================================

def draw_violin(ax, scores, x_center, color, width=0.18, linestyle="-"):
    if len(scores) < 3:
        ax.scatter(x_center, np.mean(scores),
                   color=color, s=40, zorder=5)
        return

    kde     = gaussian_kde(scores, bw_method=0.3)
    y_min   = scores.min()
    y_max   = scores.max()
    y_grid  = np.linspace(y_min, y_max, 300)
    density = kde(y_grid)
    density = density / density.max() * width

    ax.fill_betweenx(y_grid,
                     x_center - density,
                     x_center + density,
                     color=color, alpha=0.85, linewidth=0)
    ax.plot(x_center - density, y_grid,
            color=color, linewidth=0.9,
            linestyle=linestyle, alpha=0.95)
    ax.plot(x_center + density, y_grid,
            color=color, linewidth=0.9,
            linestyle=linestyle, alpha=0.95)

    median = np.median(scores)
    ax.plot([x_center - width, x_center + width],
            [median, median],
            color="white", linewidth=2.0, zorder=5)

    mean = np.mean(scores)
    ax.scatter(x_center, mean,
               color="white", s=25, zorder=6,
               edgecolors=color, linewidths=1.0)

# ============================================================
# PLOT — 2x2
# ============================================================

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
# fig.suptitle("ESM-IF", fontsize=16, fontweight="bold", y=1.0)

axes_flat = axes.flatten()

for d_idx, (dataset, ax) in enumerate(zip(datasets, axes_flat)):
    name           = dataset["name"]
    base_df, ft_df = load_dataset(dataset)

    base_neg = base_df[~base_df["positive"]]["nll"].values
    base_pos = base_df[ base_df["positive"]]["nll"].values
    ft_neg   = ft_df[~ft_df["positive"]]["nll"].values
    ft_pos   = ft_df[ ft_df["positive"]]["nll"].values

    x_base_neg = 0
    x_base_pos = INNER_SPACING
    x_ft_neg   = INNER_SPACING * 2.5
    x_ft_pos   = INNER_SPACING * 3.5

    draw_violin(ax, base_neg, x_base_neg, COLOR_NEG, VIOLIN_WIDTH, linestyle="-")
    draw_violin(ax, base_pos, x_base_pos, COLOR_POS, VIOLIN_WIDTH, linestyle="-")
    draw_violin(ax, ft_neg,   x_ft_neg,   COLOR_NEG, VIOLIN_WIDTH, linestyle="--")
    draw_violin(ax, ft_pos,   x_ft_pos,   COLOR_POS, VIOLIN_WIDTH, linestyle="--")

    mid = (x_base_pos + x_ft_neg) / 2
    ax.axvline(mid, color="grey", linewidth=0.8,
               linestyle="--", alpha=0.5, zorder=0)

    # ---- median difference ----
    med_diff_base = compute_median_diff(base_neg, base_pos)
    med_diff_ft   = compute_median_diff(ft_neg,   ft_pos)

    y_lim  = ax.get_ylim()
    y_text = y_lim[0] + (y_lim[1] - y_lim[0]) * 0.92

    x_base_center = (x_base_neg + x_base_pos) / 2
    x_ft_center   = (x_ft_neg   + x_ft_pos)   / 2

    if not np.isnan(med_diff_base):
        ax.text(x_base_center, y_text,
            f"$\\Delta$med\n{med_diff_base:.3f}",
            ha="center", va="top",
            fontsize=12,          # ← increase from 10 to 11
            color="black",
            bbox=dict(facecolor="white", edgecolor="none",
                    alpha=0.7, pad=3.5))  # ← increase pad from 1.5 to 3.0

    if not np.isnan(med_diff_ft):
        ax.text(x_ft_center, y_text,
                f"$\\Delta$med\n{med_diff_ft:.3f}",
                ha="center", va="top",
                fontsize=12, color="black",
                bbox=dict(facecolor="white", edgecolor="none",
                          alpha=0.7, pad=3.5))

    # ---- x-axis — use ax.text instead of tick labels ----
    ax.set_xticks([])  # ← remove default ticks
    y_xlabel = ax.get_ylim()[0]
    y_range  = ax.get_ylim()[1] - ax.get_ylim()[0]
    y_offset = y_xlabel - y_range * 0.04  # ← push 4% below bottom

    ax.text(x_base_center, y_offset, "ESM-IF",
            ha="center", va="top",
            fontsize=14, fontweight="bold",
            transform=ax.transData)
    ax.text(x_ft_center, y_offset, "PIF",
            ha="center", va="top",
            fontsize=14, fontweight="bold",
            transform=ax.transData)

    # ---- subplot title ----
    ax.set_title(name, fontsize=18, fontweight="bold")

    # ---- y-axis ----
    y_range = y_lim[1] - y_lim[0]
    if y_range <= 0.3:
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
    elif y_range <= 0.6:
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
    else:
        ax.yaxis.set_major_locator(MultipleLocator(0.2))

    ax.set_ylabel("Global score (↓)", fontsize=16)
    ax.tick_params(axis="y", labelsize=12)  # ← only y ticks
    ax.grid(axis="y", alpha=0.3, zorder=0)

# ---- shared legend ----
legend_elements = [
    mpatches.Patch(color=COLOR_NEG, alpha=0.85, label="Negative"),
    mpatches.Patch(color=COLOR_POS, alpha=0.85, label="Positive"),
    Line2D([0], [0], color="grey", linewidth=2, label="Median"),
    Line2D([0], [0], marker="o", color="w",
           markerfacecolor="white", markeredgecolor="grey",
           markersize=6, label="Mean"),
]

fig.legend(handles=legend_elements,
           fontsize=14, framealpha=0.9,
           loc="lower center", ncol=4,
           bbox_to_anchor=(0.5, -0.06))
            # ← change -0.04 to -0.08


plt.tight_layout()
plt.subplots_adjust(top=0.95, wspace=0.25)  # ← add wspace
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved: {output_path}")