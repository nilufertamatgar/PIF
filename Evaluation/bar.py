#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from pathlib import Path
from sklearn.metrics import roc_auc_score, roc_curve

# ============================================================
# USER SETTINGS
# ============================================================

datasets = [
    {
        "name":             "Amylase",
        "csv":              "/dapustor/nilufer/ProteinMPNN/Amylase/csvs/base_two_to_many.csv",
        "active_threshold": 0.155,
        "base_npz_folder":  "/dapustor/nilufer/ProteinMPNN/Amylase/Base_02/Test_Score_Inference",
        "ft_npz_folder":    "/dapustor/nilufer/ProteinMPNN/New_training/Amylase_Inference_1_4/CPO_two_to_many/Test_Score_Inference/score_only",
    },
    {
        "name":             "IRED",
        "csv":              "/dapustor/nilufer/ProteinMPNN/flip2_data/csvs/imine_reductase_two_to_many.csv",
        "active_threshold": -0.0015,
        "base_npz_folder":  "/dapustor/nilufer/ProteinMPNN/flip2_data/base_02_output/Test_Score_Inference",
        "ft_npz_folder":    "/dapustor/nilufer/ProteinMPNN/flip2_data/FiLM_MLP_lr_5e-3_bn001/Test_Score_Inference",
    },
    {
        "name":             "TrpB",
        "csv":              "/dapustor/nilufer/ProteinMPNN/Trbp/csvs/base_two_to_many.csv",
        "active_threshold": 1,
        "base_npz_folder":  "/dapustor/nilufer/ProteinMPNN/Trbp/Base_02/Test_Score_Inference",
        "ft_npz_folder":    "/dapustor/nilufer/ProteinMPNN/Trbp/FiLM_Act_neg/Test_Score_Inference",
    },
    {
        "name":             "NucB",
        "csv":              "/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv",
        "active_threshold": 2,
        "base_npz_folder":  "/dapustor/nilufer/ProteinMPNN/NuCB/Base_02/Test_Score_Inference",
        "ft_npz_folder":    "/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_lm_1_epoch_last/Test_Score_Inference",
    },
]

output_bar  = Path("/dapustor/nilufer/ProteinMPNN/New_training/PLOTS/auroc_bar.png")
output_roc  = Path("/dapustor/nilufer/ProteinMPNN/New_training/PLOTS/auroc_roc.png")

# ============================================================
# COLORS
# ============================================================

COLOR_BASE = "#aec6e8"   # light blue
COLOR_FT   = "#1a5f9e"  # dark blue

# ============================================================
# LOADING
# ============================================================

def load_npz_scores(npz_folder):
    npz_folder = Path(npz_folder)
    npz_files  = sorted(npz_folder.glob("*_fasta_*.npz"))
    if not npz_files:
        npz_files = sorted(npz_folder.glob("*/score_only/*_fasta_*.npz"))
    if not npz_files:
        npz_files = sorted(npz_folder.glob("*/*_fasta_*.npz"))
    if not npz_files:
        print(f"[WARN] No NPZ files in {npz_folder}")
        return pd.DataFrame(columns=["sequence", "global_score"])

    rows = []
    for f in npz_files:
        data = np.load(f, allow_pickle=True)
        rows.append({
            "sequence":     str(data["seq_str"]).strip(),
            "global_score": float(np.mean(data["global_score"])),
        })
    return pd.DataFrame(rows)


def load_targets(csv_path, split="test"):
    df = pd.read_csv(csv_path)
    df["sequence"] = df["sequence"].astype(str).str.strip()
    df["target"]   = df["target"].astype(float)
    if "set" in df.columns:
        df = df[df["set"].astype(str).str.lower() == split]
    return df[["sequence", "target"]].drop_duplicates("sequence")


def load_dataset(dataset):
    threshold = dataset["active_threshold"]
    name      = dataset["name"]
    print(f"\n[{name}]")

    truth_df = load_targets(dataset["csv"])

    base_df = load_npz_scores(dataset["base_npz_folder"])
    base_df = base_df.merge(truth_df, on="sequence", how="inner")
    base_df["positive"] = (base_df["target"] > threshold).astype(int)

    ft_df = load_npz_scores(dataset["ft_npz_folder"])
    ft_df = ft_df.merge(truth_df, on="sequence", how="inner")
    ft_df["positive"] = (ft_df["target"] > threshold).astype(int)

    print(f"  Base  pos={base_df['positive'].sum()}  neg={(~base_df['positive'].astype(bool)).sum()}")
    print(f"  FT    pos={ft_df['positive'].sum()}   neg={(~ft_df['positive'].astype(bool)).sum()}")

    return base_df, ft_df

# ============================================================
# AUROC
# ============================================================

def compute_auroc(df, score_col="global_score"):
    """
    AUROC = P(neg_score > pos_score) for NLL (lower=better)
    Negate score so higher = better → standard AUROC
    """
    if df["positive"].nunique() < 2:
        return np.nan
    # negate NLL → log-likelihood (higher=better)
    return roc_auc_score(df["positive"], -df[score_col])


def compute_roc(df, score_col="global_score"):
    """Returns fpr, tpr, auc for plotting."""
    if df["positive"].nunique() < 2:
        return None, None, np.nan
    fpr, tpr, _ = roc_curve(df["positive"], -df[score_col])
    auc          = roc_auc_score(df["positive"], -df[score_col])
    return fpr, tpr, auc

# ============================================================
# PLOT 1 — GROUPED BAR CHART
# ============================================================

def plot_bar(results, output_path):
    """
    results: list of {name, base_auroc, ft_auroc}
    """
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

    # value labels on bars
    for bar in bars_base:
        v = bar.get_height()
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                    f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")

    for bar in bars_ft:
        v = bar.get_height()
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width()/2, v + 0.005,
                    f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")

    # reference lines
    ax.axhline(0.5, color="grey",  linewidth=1.0,
               linestyle="--", label="Random (0.5)", zorder=0)
    ax.axhline(1.0, color="black", linewidth=0.8,
               linestyle=":",  label="Perfect (1.0)", zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11, fontweight="bold")
    ax.set_ylabel("AUROC", fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_title("ProteinMPNN — AUROC (Positive vs Negative discrimination)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3, zorder=0)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")

# ============================================================
# PLOT 2 — ROC CURVES (2x2)
# ============================================================
# ============================================================
# PLOT 2 — ROC CURVES (2x2)
# ============================================================

def plot_roc_curves(results, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    fig.suptitle("ProteinMPNN — ROC Curves",
                 fontsize=18, fontweight="bold", y=1.0)
    axes_flat = axes.flatten()

    plt.tight_layout()
    plt.subplots_adjust(top=0.93)  # ← add top=0.93

    for ax, r in zip(axes_flat, results):
        if r["base_fpr"] is not None:
            ax.plot(r["base_fpr"], r["base_tpr"],
                    color=COLOR_BASE, linewidth=2,
                    label=f"ProteinMPNN (AUC={r['base_auc']:.3f})")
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

    # AUROC
    base_auroc = compute_auroc(base_df)
    ft_auroc   = compute_auroc(ft_df)
    print(f"  [{name}] Base AUROC={base_auroc:.3f} | FT AUROC={ft_auroc:.3f}")

    bar_results.append({
        "name":       name,
        "base_auroc": base_auroc,
        "ft_auroc":   ft_auroc,
    })

    # ROC curves
    base_fpr, base_tpr, base_auc = compute_roc(base_df)
    ft_fpr,   ft_tpr,   ft_auc   = compute_roc(ft_df)

    roc_results.append({
        "name":     name,
        "base_fpr": base_fpr, "base_tpr": base_tpr, "base_auc": base_auc,
        "ft_fpr":   ft_fpr,   "ft_tpr":   ft_tpr,   "ft_auc":   ft_auc,
    })

# plot
plot_bar(bar_results, output_bar)
plot_roc_curves(roc_results, output_roc)