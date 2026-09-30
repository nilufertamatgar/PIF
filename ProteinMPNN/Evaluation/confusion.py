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
EXPERIMENT= "Case_3_different_lm"

ground_truth_csv = "/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv"  

# models = [
#     {"name": "lambda_1_epoch_best","csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_cls_3_old_lm_1/{SPLIT}_Score_Inference_2/5OMT_classification.csv"},
#     {"name": "lambda_1_epoch_1","csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch1/{SPLIT}_Score_Inference/5OMT_classification.csv"},
#     {"name": "lambda_1_epoch_5","csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch5_step10035/{SPLIT}_Score_Inference/5OMT_classification.csv"},
#     {"name": "lambda_1_epoch_10",  "csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch10_step20070/{SPLIT}_Score_Inference/5OMT_classification.csv"},
#     {"name": "lambda_1_epoch_25",  "csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch25_step50175/{SPLIT}_Score_Inference/5OMT_classification.csv"},
#     {"name": "lambda_1_epoch_last",  "csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch_last/{SPLIT}_Score_Inference/5OMT_classification.csv"},
  
# ]
models = [
    {"name": "lambda_1","csv": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_cls_3_old_lm_1/{SPLIT}_Score_Inference_2/5OMT_classification.csv"},
    {"name": "lambda_05","csv":f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_cls_3_old_lm_05/{SPLIT}_Score_Inference_2/5OMT_classification.csv"},
    {"name": "lambda_01","csv":f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_cls_3_old_lm_01/{SPLIT}_Score_Inference_2/5OMT_classification.csv"},
    
  
]

ACTIVE_CLASSES = [3]  # both treated as active

topk_values  = [10,100,176]   # K values for EF@K

output_png = f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/MATRIX/{EXPERIMENT}/{SPLIT}/output3.png"
output_csv = f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/MATRIX/{EXPERIMENT}/{SPLIT}/summary3.csv"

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

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix

def compute_metrics(merged, active_classes):
    true_labels = merged["target"].values
    pred_labels = merged["predicted_class"].values

    # binary: active={2,3}=1, not_active={0,1}=0
    true_binary = np.isin(true_labels, active_classes).astype(int)
    pred_binary = np.isin(pred_labels, active_classes).astype(int)

    accuracy       = accuracy_score(true_labels, pred_labels)
    active_accuracy = accuracy_score(true_binary, pred_binary)
    precision      = precision_score(true_binary, pred_binary, zero_division=0)
    recall         = recall_score(true_binary, pred_binary, zero_division=0)
    f1_active      = f1_score(true_binary, pred_binary, zero_division=0)

    # 2x2 confusion matrix: active vs not-active
    cm = confusion_matrix(true_binary, pred_binary, labels=[0, 1])

    return {
        "accuracy":        accuracy,
        "active_accuracy": active_accuracy,
        "precision":       precision,
        "recall":          recall,
        "f1_active":       f1_active,
        "cm":              cm,
    }

# ============================================================
# LOAD AND PROCESS ALL MODELS
# ============================================================

all_results = []

for model in models:
    name = model["name"]
    csv  = model["csv"]

    pred_df = pd.read_csv(csv)
    pred_df["sequence"]        = pred_df["sequence"].astype(str).str.strip()
    pred_df["predicted_class"] = pred_df["predicted_class"].astype(int)

    # merge with ground truth
    merged    = pred_df.merge(truth_df, on="sequence", how="inner")
    n_matched = len(merged)
    print(f"[{name}] matched={n_matched}")

    if n_matched == 0:
        print(f"[{name}] No sequences matched, skipping")
        continue

    metrics = compute_metrics(merged, ACTIVE_CLASSES)

    all_results.append({
        "name":    name,
        "merged":  merged,
        "metrics": metrics,
        "n":       n_matched,
    })

# ============================================================
# PLOT — confusion matrix only
# ============================================================

n_models = len(all_results)
fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))

if n_models == 1:
    axes = [axes]

summary_rows = []

for ax, result in zip(axes, all_results):
    name    = result["name"]
    metrics = result["metrics"]
    n       = result["n"]
    cm      = metrics["cm"]

    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred_not_active", "pred_active"], rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(["true_not_active", "true_active"], fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(
        f"{name}\n"
        f"acc={metrics['accuracy']:.3f} | "
        f"active_acc={metrics['active_accuracy']:.3f}\n"
        f"precision={metrics['precision']:.3f} | "
        f"recall={metrics['recall']:.3f} | "
        f"F1={metrics['f1_active']:.3f}",
        fontsize=8,
    )

    # annotate TN/FP/FN/TP
    labels_cm = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i,
                    f"{labels_cm[i][j]}\n{cm[i, j]}",
                    ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    summary_rows.append({
        "model":          name,
        "n_sequences":    n,
        "accuracy":       metrics["accuracy"],
        "active_accuracy":metrics["active_accuracy"],
        "precision":      metrics["precision"],
        "recall":         metrics["recall"],
        "f1_active":      metrics["f1_active"],
        "TP":             int(cm[1, 1]),
        "FP":             int(cm[0, 1]),
        "FN":             int(cm[1, 0]),
        "TN":             int(cm[0, 0]),
    })

fig.suptitle(
    f"Classification Evaluation (active classes={ACTIVE_CLASSES})",
    fontsize=13,
)
fig.tight_layout()

os.makedirs(os.path.dirname(output_png), exist_ok=True)
fig.savefig(output_png, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Saved plot: {output_png}")

# ============================================================
# SUMMARY CSV
# ============================================================

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(output_csv, index=False)
print(f"Saved summary: {output_csv}")
print(summary_df.to_string(index=False))

if __name__=="__main__":
    pass
