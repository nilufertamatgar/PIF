#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve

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
        "active_threshold": 2.0,
        "base_csv":         "/home/proif/nilufer/ESM_IF/NuCB/Baseline/test/chain_A/5OMT_A_scores.csv",
        "ft_csv":           "/home/proif/nilufer/ESM_IF/NuCB/Case_3_lm_1_last/test/chain_A/5OMT_A_scores.csv",
        "ground_truth_csv": "/home/proif/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv",
    },
]

output_bar = Path("/home/proif/nilufer/ESM_IF/PLOTS/auroc_bar.png")
output_roc = Path("/home/proif/nilufer/ESM_IF/PLOTS/auroc_roc.png")

# ============================================================
# COLORS
# ============================================================

COLOR_BASE = "#aec6e8"
COLOR_FT   = "#1a5f9e"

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
    return df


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

    base_df["positive"] = (base_df["target"] > threshold).astype(int)
    ft_df["positive"]   = (ft_df["target"]   > threshold).astype(int)

    print(f"  Base  pos={base_df['positive'].sum()}  neg={(~base_df['positive'].astype(bool)).sum()}")
    print(f"  FT    pos={ft_df['positive'].sum()}   neg={(~ft_df['positive'].astype(bool)).sum()}")

    return base_df, ft_df

# ============================================================
# AUROC — uses nll column, no negation needed (already negated)
# ============================================================

def compute_auroc(df, score_col="nll"):
    if df["positive"].nunique() < 2:
        return np.nan
    # nll is already negated LL → higher nll = worse
    # for AUROC: positive should have lower nll → negate again
    return roc_auc_score(df["positive"], -df[score_col])


def compute_roc(df, score_col="nll"):
    if df["positive"].nunique() < 2:
        return None, None, np.nan
    fpr, tpr, _ = roc_curve(df["positive"], -df[score_col])
    auc          = roc_auc_score(df["positive"], -df[score_col])
    return fpr, tpr, auc

# ============================================================
# PLOT 1 — GROUPED BAR
# ============================================================

def plot_bar(results, output_path):
    fig, ax = plt.subplots(figsize=(8, 4))

    x     = np.arange(len(results))
    width = 0.35

    base_aurocs = [r["base_auroc"] for r in results]
    ft_aurocs   = [r["ft_auroc"]   for r in results]
    names       = [r["name"]       for r in results]

    bars_base = ax.bar(x - width/2, base_aurocs, width,
                       color=COLOR_BASE, label="Baseline", zorder=3)
    bars_ft   = ax.bar(x + width/2, ft_aurocs,   width,
                       color=COLOR_FT,   label="PIF",      zorder=3)

    for bar in list(bars_base) + list(bars_ft):
        v = bar.get_height()
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                    f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")

    ax.axhline(0.5, color="grey",  linewidth=1.0,
               linestyle="--", label="Random (0.5)", zorder=0)
    ax.axhline(1.0, color="black", linewidth=0.8,
               linestyle=":",  label="Perfect (1.0)", zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11, fontweight="bold")
    ax.set_ylabel("AUROC", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_title("ESM-IF — AUROC (Positive vs Negative discrimination)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.9, loc="lower right")  # ← add loc="lower right"
    ax.grid(axis="y", alpha=0.3, zorder=0)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")

# ============================================================
# PLOT 2 — ROC CURVES (2x2)
# ============================================================

def plot_roc_curves(results, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    fig.suptitle("ESM-IF — ROC Curves",
                 fontsize=18, fontweight="bold", y=1.0)
    axes_flat = axes.flatten()

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)  # ← add top=0.93

    for ax, r in zip(axes_flat, results):
        if r["base_fpr"] is not None:
            ax.plot(r["base_fpr"], r["base_tpr"],
                    color=COLOR_BASE, linewidth=2,
                    label=f"ESM-IF (AUC={r['base_auc']:.3f})")
        if r["ft_fpr"] is not None:
            ax.plot(r["ft_fpr"], r["ft_tpr"],
                    color=COLOR_FT, linewidth=2,
                    label=f"PIF (AUC={r['ft_auc']:.3f})")

        ax.plot([0, 1], [0, 1], color="grey",
                linewidth=1, linestyle="--", label="Random")

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("False Positive Rate", fontsize=13)
        ax.set_ylabel("True Positive Rate", fontsize=13)
        ax.set_title(r["name"], fontsize=16, fontweight="bold")
        # ax.legend(fontsize=8, framealpha=0.9)
        ax.legend(fontsize=10, framealpha=0.9, loc="lower right")  # ← add loc="lower right"
        ax.grid(alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")

# ============================================================
# MAIN
# ============================================================

bar_results = []
roc_results = []

for dataset in datasets:
    name           = dataset["name"]
    base_df, ft_df = load_dataset(dataset)

    base_auroc = compute_auroc(base_df)
    ft_auroc   = compute_auroc(ft_df)
    print(f"  [{name}] Base AUROC={base_auroc:.3f} | FT AUROC={ft_auroc:.3f}")

    bar_results.append({
        "name":       name,
        "base_auroc": base_auroc,
        "ft_auroc":   ft_auroc,
    })

    base_fpr, base_tpr, base_auc = compute_roc(base_df)
    ft_fpr,   ft_tpr,   ft_auc   = compute_roc(ft_df)

    roc_results.append({
        "name":     name,
        "base_fpr": base_fpr, "base_tpr": base_tpr, "base_auc": base_auc,
        "ft_fpr":   ft_fpr,   "ft_tpr":   ft_tpr,   "ft_auc":   ft_auc,
    })

plot_bar(bar_results, output_bar)
plot_roc_curves(roc_results, output_roc)