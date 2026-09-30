#!/usr/bin/env python3

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
)

SPLIT = "Train"
EXPERIMENT= "Case3_different_epochs"

ground_truth_csv = "/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv"  # has 'sequence' and 'target' columns

models = [
    {"name": "lambda_1_epoch_best","csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_cls_3_old_lm_1/{SPLIT}_Score_Inference_2/5OMT_classification.csv"},
    {"name": "lambda_1_epoch_1","csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch1/{SPLIT}_Score_Inference/5OMT_classification.csv"},
    {"name": "lambda_1_epoch_5","csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch5_step10035/{SPLIT}_Score_Inference/5OMT_classification.csv"},
    {"name": "lambda_1_epoch_10",  "csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch10_step20070/{SPLIT}_Score_Inference/5OMT_classification.csv"},
    {"name": "lambda_1_epoch_25",  "csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch25_step50175/{SPLIT}_Score_Inference/5OMT_classification.csv"},
    {"name": "lambda_1_epoch_last",  "csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch_last/{SPLIT}_Score_Inference/5OMT_classification.csv"},
  
]

ACTIVE_CLASS = 3        # class to use for EF@K
# topk_values  = [8]   # K values for EF@K
topk_values  = [10,100,176]   # K values for EF@K

output_png = f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Classifier_results/{EXPERIMENT}/{SPLIT}/output.png"
output_csv = f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Classifier_results/{EXPERIMENT}/{SPLIT}/summary.csv"

os.makedirs(os.path.dirname(output_png),exist_ok=True)
# ============================================================
# LOAD GROUND TRUTH
# ============================================================

truth_df = pd.read_csv(ground_truth_csv)
truth_df["sequence"] = truth_df["sequence"].astype(str).str.strip()
truth_df = truth_df[["sequence", "target"]].drop_duplicates("sequence")
truth_df["target"] = truth_df["target"].astype(int)

# ============================================================
# METRICS
# ============================================================

def compute_ef_at_k(df, k, active_class, score_col="prob_active"):
    """EF@K using prob_active as ranking score (higher = better)."""
    n_total = len(df)
    if n_total < k:
        return None
    n_active_total = (df["target"] == active_class).sum()
    if n_active_total == 0:
        return None
    top_k = df.sort_values(score_col, ascending=False).head(k)
    n_active_in_topk = (top_k["target"] == active_class).sum()
    return (n_active_in_topk / k) / (n_active_total / n_total)


from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix

def compute_metrics(merged, active_class):
    true_labels = merged["target"].values
    pred_labels = merged["predicted_class"].values
    present_classes = sorted(set(true_labels.tolist()) | set(pred_labels.tolist()))

    # Overall accuracy
    accuracy = accuracy_score(true_labels, pred_labels)

    # Active class accuracy — only sequences where true label is active_class
    active_mask = (merged["target"] == active_class).values
    if active_mask.sum() > 0:
        active_accuracy = accuracy_score(
            true_labels[active_mask],
            pred_labels[active_mask],
        )
    else:
        active_accuracy = 0.0

    # Precision, Recall, F1 for active class
    # treat it as one-vs-rest: active_class=1, rest=0
    true_binary = (true_labels == active_class).astype(int)
    pred_binary = (pred_labels == active_class).astype(int)

    precision = precision_score(true_binary, pred_binary, zero_division=0)
    recall    = recall_score(true_binary, pred_binary, zero_division=0)
    f1_active = f1_score(true_binary, pred_binary, zero_division=0)

    # Confusion matrix for active class only (2x2: active vs not-active)
    cm = confusion_matrix(true_binary, pred_binary, labels=[0, 1])
    # rows: true [not_active, active]
    # cols: pred [not_active, active]

    return {
        "accuracy":         accuracy,
        "active_accuracy":  active_accuracy,
        "precision":        precision,
        "recall":           recall,
        f"f1_class_{active_class}": f1_active,
        "cm":               cm,
        "present_classes":  ["not_active", f"class_{active_class}"],
    }

# ============================================================
# LOAD AND PROCESS ALL MODELS
# ============================================================

all_results = []

for model in models:
    name    = model["name"]
    csv     = model["csv"]

    pred_df = pd.read_csv(csv)
    pred_df["sequence"] = pred_df["sequence"].astype(str).str.strip()
    pred_df["predicted_class"] = pred_df["predicted_class"].astype(int)

    # prob column for active class
    prob_col = f"prob_class_{ACTIVE_CLASS}"
    if prob_col not in pred_df.columns:
        raise KeyError(f"[{name}] Column '{prob_col}' not found in {csv}")

    pred_df = pred_df.rename(columns={prob_col: "prob_active"})

    # merge with ground truth
    merged = pred_df.merge(truth_df, on="sequence", how="inner")
    n_matched = len(merged)
    print(f"[{name}] matched={n_matched}")

    if n_matched == 0:
        print(f"[{name}] No sequences matched, skipping")
        continue

    # classification metrics
    metrics = compute_metrics(merged, ACTIVE_CLASS)

    # EF@K
    ef_dict = {}
    for k in topk_values:
        ef = compute_ef_at_k(merged, k, ACTIVE_CLASS)
        ef_dict[f"EF@{k}"] = ef

    all_results.append({
        "name":    name,
        "merged":  merged,
        "metrics": metrics,
        "ef":      ef_dict,
        "n":       n_matched,
    })

# ============================================================
# PLOT
# ============================================================

n_models = len(all_results)

# layout: one row per model
# columns: confusion matrix | EF@K bar
fig = plt.figure(figsize=(12, 5 * n_models))
gs  = gridspec.GridSpec(n_models, 2, width_ratios=[1.2, 1], hspace=0.5, wspace=0.4)

summary_rows = []

for row_idx, result in enumerate(all_results):
    name    = result["name"]
    metrics = result["metrics"]
    ef      = result["ef"]
    n       = result["n"]

    cm              = metrics["cm"]
    present_classes = metrics["present_classes"]

    # ---- Confusion matrix (active vs not-active) ----
    ax_cm = fig.add_subplot(gs[row_idx, 0])
    im = ax_cm.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels([f"pred_not_active", f"pred_class_{ACTIVE_CLASS}"],
                          rotation=45, ha="right", fontsize=8)
    ax_cm.set_yticklabels([f"true_not_active", f"true_class_{ACTIVE_CLASS}"],
                          fontsize=8)
    ax_cm.set_xlabel("Predicted")
    ax_cm.set_ylabel("True")
    ax_cm.set_title(
        f"{name}\n"
        f"acc={metrics['accuracy']:.3f} | "
        f"active_acc={metrics['active_accuracy']:.3f}\n"
        f"precision={metrics['precision']:.3f} | "
        f"recall={metrics['recall']:.3f} | "
        f"F1={metrics[f'f1_class_{ACTIVE_CLASS}']:.3f}",
        fontsize=8,
    )

    # annotate cells
    # cm layout:
    # [TN, FP]
    # [FN, TP]
    labels_cm = [
        ["TN", "FP"],
        ["FN", "TP"],
    ]
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i,
                       f"{labels_cm[i][j]}\n{cm[i, j]}",
                       ha="center", va="center", fontsize=9,
                       color="white" if cm[i, j] > cm.max() / 2 else "black")

    # ---- EF@K bar ----
    ax_ef = fig.add_subplot(gs[row_idx, 1])

    k_labels = list(ef.keys())
    k_vals   = [ef[k] if ef[k] is not None else 0.0 for k in k_labels]

    bars = ax_ef.bar(k_labels, k_vals, color="steelblue", width=0.4)
    ax_ef.axhline(1.0, ls="--", c="grey", lw=1, label="random")
    ax_ef.set_title(f"{name} — EF@K (prob_class_{ACTIVE_CLASS})", fontsize=9)
    ax_ef.set_ylabel("Enrichment Factor")
    ax_ef.grid(axis="y", alpha=0.3)
    ax_ef.legend(fontsize=7)

    for bar, v in zip(bars, k_vals):
        ax_ef.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                   f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    # ---- summary row ----
    summary_rows.append({
        "model":                        name,
        "n_sequences":                  n,
        "accuracy":                     metrics["accuracy"],
        "active_accuracy":              metrics["active_accuracy"],
        "precision":                    metrics["precision"],
        "recall":                       metrics["recall"],
        f"f1_class_{ACTIVE_CLASS}":     metrics[f"f1_class_{ACTIVE_CLASS}"],
        **{k: v for k, v in ef.items()},
    })
   

fig.suptitle(
    f"Classification & Retrieval Evaluation (active class={ACTIVE_CLASS})",
    fontsize=13, y=1.01,
)

plt.savefig(output_png, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved plot: {output_png}")

# ============================================================
# SUMMARY CSV
# ============================================================

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(output_csv, index=False)
print(f"Saved summary: {output_csv}")

print("\n" + "=" * 60)
print(summary_df.to_string(index=False))

if __name__ == "__main__":
    pass