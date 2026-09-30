#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# USER SETTINGS
# ============================================================

DATASET="IRED"
input_csv = "/dapustor/nilufer/ProteinMPNN/flip2_data/csvs/imine_reductase_two_to_many.csv"  # Input sequences file
# input_csv = "/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv"  # Input sequences file-- NuCB
# input_csv = "/home/proif/nilufer/ProteinMPNN/Trbp/csvs/base_two_to_many.csv"    #Trbp

EXPERIMENT = "FiLM_tau"  # name of the output directory
SPLIT = "test"  # test, valid, train
SCORE_SPLIT = "Test"  # Test, Train, Valid
split_to_analyze = SPLIT


#NUCB

# models = [
#     {
#         "name": "ProteinMPNN_base_020",
#         "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/NuCB/Base_02/{SCORE_SPLIT}_Score_Inference",
#     },
    
#     {
#         "name": "FiLM_Act_neg",
#         "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/NuCB/FiLM_Act_neg/{SCORE_SPLIT}_Score_Inference",
#     },
   
#     {
#         "name": "FiLM_Act_neg_pos_th_1",
#         "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/FiLM_Act_neg_pos_th_1/{SCORE_SPLIT}_Score_Inference",
#     },
#     {
#         "name": "FiLM_Act_neg_tau_1_pos_th_1",
#         "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/FiLM_Act_neg_tau_1_pos_th_1/{SCORE_SPLIT}_Score_Inference",
#     },
# ]

#Amylase

# models = [
#     {
#         "name": "ProteinMPNN_base_020",
#         "score_base_dir": f"/home/proif/nilufer/ProteinMPNN/Amylase/Base_02/{SCORE_SPLIT}_Score_Inference",
#     },
#     {
#         "name": "FiLM_gate_WT_neg",
#         "score_base_dir": f"/home/proif/nilufer/ProteinMPNN/Amylase/FiLM_gate_WT_neg/{SCORE_SPLIT}_Score_Inference",
#     },
#     {
#         "name":"FiLM_gate_WT_neg_wt_loss_0.5",
#         "score_base_dir": f"/home/proif/nilufer/ProteinMPNN/Amylase/WT_neg_wt_loss_tau_0.5/{SCORE_SPLIT}_Score_Inference",
#     },
#     {
#         "name":"FiLM_gate_WT_neg_wt_loss_0.8",
#         "score_base_dir": f"/home/proif/nilufer/ProteinMPNN/Amylase/WT_neg_wt_loss_tau_0.8/{SCORE_SPLIT}_Score_Inference",
#     }
#     ]


# IRED
models = [
#     {
#         "name": "No_FiLM",
#         "score_base_dir":f"/home/proif/nilufer/ProteinMPNN/IRED/2_to_Many_otf/{SCORE_SPLIT}_Score_Inference",
#     },
#     {
#         "name":"FiLM",
#         "score_base_dir": f"/home/proif/nilufer/ProteinMPNN/IRED/FiLM_MLP_lr_5e-3_bn001/{SCORE_SPLIT}_Score_Inference",
#     },
#     {
#         "name": "FiLM_wt_loss_0.5",
#         "score_base_dir": f"/home/proif/nilufer/ProteinMPNN/IRED/FiLM_wt_loss_tau_0.5/{SCORE_SPLIT}_Score_Inference",
#     },
    {
        "name": "FiLM_wt_loss_0.3",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/IRED_Inference/FiLM_tau_0.3/{SCORE_SPLIT}_Score_Inference",
    },
]

# models = [
#     {
#         "name": "ProteinMPNN_base_020",
#         "score_base_dir": f"/home/proif/nilufer/ProteinMPNN/Trbp/base_02/{SCORE_SPLIT}_Score_Inference",
#     },

#     {
#         "name": "Act_neg",
#         "score_base_dir":f"/home/proif/nilufer/ProteinMPNN/Trbp/Act_neg/{SCORE_SPLIT}_Score_Inference",
#     },
#     {
#         "name":"FiLM_Act_neg",
#         "score_base_dir": f"/home/proif/nilufer/ProteinMPNN/Trbp/FiLM_Act_neg/{SCORE_SPLIT}_Score_Inference",
#     },
#     {
#          "name":"FiLM_Act_neg_tau_0.5",
#          "score_base_dir": f"/home/proif/nilufer/ProteinMPNN/Trbp/FiLM_Act_neg_tau_0.5/{SCORE_SPLIT}_Score_Inference",
#     }
# ]
    

output_dir = Path(
    f"/dapustor/nilufer/ProteinMPNN/New_training/{DATASET}_Inference/score_k-analysis/{EXPERIMENT}/{SPLIT}"
)



topk_values = [10, 100, 500, 1000]


def parse_boolish(value):
    if isinstance(value, bool):
        return value

    value = str(value).strip().lower()
    return value in {"true", "1", "yes", "y", "t"}

def load_score_npz_files(score_base_dir, model_name):
    score_base_dir = Path(score_base_dir)

    # Layout A (flat):   <base>/score_only/*_fasta_*.npz
    npz_files = sorted(score_base_dir.glob("score_only/*_fasta_*.npz"))
    layout = "flat"

    # Layout B (nested): <base>/test_*/score_only/*_fasta_*.npz
    if not npz_files:
        npz_files = sorted(score_base_dir.glob("*/score_only/*_fasta_*.npz"))
        layout = "nested"

    print(f"[{model_name}] Found {len(npz_files)} NPZ files ({layout}) in {score_base_dir}")

    if not npz_files:
        raise FileNotFoundError(
            f"[{model_name}] No '*_fasta_*.npz' under {score_base_dir}\n"
            f"  tried: score_only/*_fasta_*.npz  and  */score_only/*_fasta_*.npz"
        )

    rows = []
    for npz_file in npz_files:
        data = np.load(npz_file, allow_pickle=True)
        scores = data["score"]

        # Under the nested layout parts[-3] is the test_* dir; under the flat
        # layout it's the base dir. Use the parent of score_only either way.
        test_id = npz_file.parent.parent.name

        rows.append(
            {
                "model": model_name,
                "test_id": test_id,
                "sequence": str(data["seq_str"]),
                "mean_score": float(np.mean(scores)),
                "std_score": float(np.std(scores)),
                "num_scores": len(scores),
                "npz_path": str(npz_file),
            }
        )

    return pd.DataFrame(rows)


def get_split_df(df, split_name):
    df = df.copy()
    df["sequence"] = df["sequence"].astype(str).str.strip()

    if split_name == "all":
        return df

    # Format 1: sequence,set,validation,target
    if "set" in df.columns and "validation" in df.columns:
        set_col = df["set"].astype(str).str.strip().str.lower()

        if split_name == "test":
            return df[set_col == "test"].copy()

        if split_name == "train":
            val_col = df["validation"].apply(parse_boolish)
            return df[(set_col == "train") & (~val_col)].copy()

        if split_name in ["valid", "val", "validation"]:
            val_col = df["validation"].apply(parse_boolish)
            return df[(set_col == "train") & (val_col)].copy()

    # Format 2: sequence,target,num_mutations,split
    elif "split" in df.columns:
        split_col = df["split"].astype(str).str.strip().str.lower()

        if split_name == "train":
            return df[split_col == "train"].copy()

        if split_name in ["valid", "val", "validation"]:
            return df[split_col.isin(["valid", "val", "validation"])].copy()

        if split_name == "test":
            return df[split_col == "test"].copy()

    raise ValueError(f"Unknown or unsupported split: {split_name}")

def compute_k_overlap(df, model_name, k, mode):
    model_df = df[df["model"] == model_name].copy()

    if len(model_df) < k:
        return None, []

    
    if mode == "top":
        # Best experimental sequences = highest target
        # Best model sequences = lowest NLL score
        target_k = model_df.sort_values("target", ascending=False).head(k)
        model_k = model_df.sort_values("mean_score", ascending=True).head(k)

    elif mode == "bottom":
        # Worst experimental sequences = lowest target
        # Worst model sequences = highest NLL score
        target_k = model_df.sort_values("target", ascending=True).head(k)
        model_k = model_df.sort_values("mean_score", ascending=False).head(k)

    else:
        raise ValueError(f"Unknown mode: {mode}")

    target_ids = set(target_k.index)
    model_ids = set(model_k.index)
    overlap_ids = target_ids & model_ids

    summary = {
        "model": model_name,
        "mode": mode,
        "k": k,
        "num_samples": len(model_df),
        "overlap_count": len(overlap_ids),
        "overlap_fraction": len(overlap_ids) / k,
        "pearson_target_vs_score": model_df["target"].corr(model_df["mean_score"], method="pearson"),
        "spearman_target_vs_score": model_df["target"].corr(model_df["mean_score"], method="spearman"),
    }

    details = []
    selected_ids = target_ids | model_ids

    for idx, row in model_df.loc[list(selected_ids)].iterrows():
        details.append({
            "model": model_name,
            "mode": mode,
            "k": k,
            "test_id": row["test_id"],
            "sequence": row["sequence"],
            "target": row["target"],
            "mean_score": row["mean_score"],
            "in_target_k": idx in target_ids,
            "in_model_k": idx in model_ids,
            "overlaps_k": idx in overlap_ids,
            "npz_path": row["npz_path"],
        })

    return summary, details



def plot_grouped_bar(summary_df, output_dir, mode):
    plot_df = summary_df[summary_df["mode"] == mode].copy()

    if plot_df.empty:
        print(f"No data found for mode={mode}, skipping plot.")
        return

    model_order = [m["name"] for m in models]
    k_order = topk_values

    x = np.arange(len(model_order))
    width = 0.8 / len(k_order)

    plt.figure(figsize=(14, 6))

    for i, k in enumerate(k_order):
        k_df = plot_df[plot_df["k"] == k]

        values = []
        labels = []

        for model_name in model_order:
            row = k_df[k_df["model"] == model_name]

            if row.empty:
                values.append(np.nan)
                labels.append("")
            else:
                overlap = int(row.iloc[0]["overlap_count"])
                values.append(overlap)
                # only overlap/k on each bar now
                labels.append(f"{overlap}/{k}")

        positions = x + (i - (len(k_order) - 1) / 2) * width

        bars = plt.bar(
            positions,
            values,
            width,
            label=f"{mode.capitalize()}-{k}",
        )

        for bar, label in zip(bars, labels):
            if label == "" or np.isnan(bar.get_height()):
                continue

            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(k_order) * 0.01,
                label,
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )

    # --- print Pearson / Spearman ONCE per model ---
    for model_idx, model_name in enumerate(model_order):
        model_rows = plot_df[plot_df["model"] == model_name]
        if model_rows.empty:
            continue

        pearson = model_rows.iloc[0]["pearson_target_vs_score"]
        spearman = model_rows.iloc[0]["spearman_target_vs_score"]

        plt.text(
            x[model_idx],
            max(k_order) * 1.12,
            f"p={pearson:.3f}\ns={spearman:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    ylabel = f"Overlap count with true Target {mode.capitalize()}-K"
    title = f"{EXPERIMENT}: {mode.capitalize()}-K Retrieval Overlap"

    plt.ylabel(ylabel)
    plt.title(title)

    plt.xticks(x, model_order, rotation=30, ha="right")
    plt.ylim(0, max(k_order) * 1.2)

    plt.legend(title="K")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plot_path = output_dir / f"{mode}k_overlap_grouped_bar_plot.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print(f"Saved plot: {plot_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    output_dir.mkdir(parents=True, exist_ok=True)

    original_df = pd.read_csv(input_csv)

    required_base_cols = {"sequence", "target"}
    missing = required_base_cols - set(original_df.columns)
    if missing:
        raise KeyError(f"Missing required columns in input CSV: {missing}")

    if not (
        ("set" in original_df.columns and "validation" in original_df.columns)
        or ("split" in original_df.columns)
    ):
        raise KeyError(
            "Input CSV must contain either ('set' and 'validation') "
            "or 'split'. "
            f"Available columns: {list(original_df.columns)}"
        )

    split_df = get_split_df(original_df, split_to_analyze)

    split_df = split_df[["sequence", "target"]].copy()
    split_df["sequence"] = split_df["sequence"].astype(str).str.strip()
    split_df["target"] = split_df["target"].astype(float)

    all_model_scores = []

    for model in models:
        model_df = load_score_npz_files(
            model["score_base_dir"],
            model["name"],
        )

        model_df["sequence"] = model_df["sequence"].astype(str).str.strip()

        merged = model_df.merge(
            split_df,
            on="sequence",
            how="left",
        )

        missing_targets = merged["target"].isna().sum()
        print(
            f"[{model['name']}] matched={len(merged) - missing_targets}, "
            f"missing_target={missing_targets}"
        )

        merged = merged.dropna(subset=["target"]).copy()
        all_model_scores.append(merged)

    scored_df = pd.concat(all_model_scores, ignore_index=True)

    scored_csv = output_dir / "all_model_score_target_matched.csv"
    scored_df.to_csv(scored_csv, index=False)
    print(f"Saved matched score CSV: {scored_csv}")

    summary_rows = []
    detail_rows = []

    for model in models:
        model_name = model["name"]

        for mode in ["top", "bottom"]:
            for k in topk_values:
                summary, details = compute_k_overlap(
                    scored_df,
                    model_name,
                    k,
                    mode,
                )

                if summary is None:
                    print(f"Skipping {model_name} {mode}-{k}: not enough rows")
                    continue

                summary_rows.append(summary)
                detail_rows.extend(details)

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(detail_rows)

    summary_csv = output_dir / "top_bottom_k_overlap_summary.csv"
    detail_csv = output_dir / "top_bottom_k_overlap_details.csv"

    summary_df.to_csv(summary_csv, index=False)
    detail_df.to_csv(detail_csv, index=False)

    print(f"Saved summary CSV: {summary_csv}")
    print(f"Saved detail CSV: {detail_csv}")

    plot_grouped_bar(summary_df, output_dir, mode="top")
    plot_grouped_bar(summary_df, output_dir, mode="bottom")
    print("\nSummary:")
    print(summary_df)

if __name__ =="__main__":
    main()

