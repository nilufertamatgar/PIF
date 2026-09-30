#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS
# ============================================================
input_csv = "/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv"

EXPERIMENT = "Case_3_different_epochs"
SPLIT = "test"
SCORE_SPLIT = "Test"

POSITIVE_TARGETS = {2,3}          # {3} or {2,3} etc.

# How many top-ranked sequences to call positive.
#   None -> K = n_pos (budget-matched: precision == recall == F1)
#   int  -> fixed cutoff, e.g. a realistic screening budget
K_VALUES = [10, 100,9222]
# K_VALUES = None

models = [
    {
        "name": "ProteinMPNN_base_020",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/NuCB/Base_02/{SCORE_SPLIT}_Score_Inference",
    },
    # {
    #     "name": "SPPO",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/SPPO/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "FPA",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/FPA_no_real_neg/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "FPA_no_co",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/FPA_no_co/{SCORE_SPLIT}_Score_Inference",
    # },
   
    # {
    #     "name": "FPA_no_film",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/FPA_real_neg/{SCORE_SPLIT}_Score_Inference",
    # },
    {
        "name": "CPO_paper",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_paper/{SCORE_SPLIT}_Score_Inference",
    },

    # {
    #     "name": "CPO_v2",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_merge_0_1/{SCORE_SPLIT}_Score_Inference",
    # },

    # {
    #     "name": "CPO_cls_4_lm_1",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_cls_4_lm_1/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "CPO_cls_4_lm_05",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_cls_4_lm_05/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "CPO_cls_4_lm_01",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_cls_4_lm_01/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "CPO_v2",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_merge_0_1/{SCORE_SPLIT}_Score_Inference",
    # },
    {
        "name": "Case_3_epoch_best",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_cls_3_old_lm_1/{SCORE_SPLIT}_Score_Inference",
    },
    {
        "name": "Case_3_epoch_1",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch1/{SCORE_SPLIT}_Score_Inference",
    },
     {
        "name": "Case_3_epoch_last",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch_last/{SCORE_SPLIT}_Score_Inference",
    },
    {
        "name": "Case_3_epoch_10",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_epoch10_step20070/{SCORE_SPLIT}_Score_Inference",
    },
    

]

POS_LABEL = "+".join(str(t) for t in sorted(POSITIVE_TARGETS))
POS_TAG = "_".join(str(t) for t in sorted(POSITIVE_TARGETS))

output_dir = Path(f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/prf1/{EXPERIMENT}/{SPLIT}")
output_csv = output_dir / f"confusion_counts_target{POS_TAG}.csv"


def k_label(k):
    return "n_pos" if k is None else str(k)


# ============================================================
# LOADING
# ============================================================
def parse_boolish(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in {"true", "1", "yes", "y", "t"}


def load_score_npz_files(score_base_dir, model_name):
    score_base_dir = Path(score_base_dir)

    npz_files = sorted(score_base_dir.glob("score_only/*_fasta_*.npz"))
    layout = "flat"

    if not npz_files:
        npz_files = sorted(score_base_dir.glob("*/score_only/*_fasta_*.npz"))
        layout = "nested"

    print(f"[{model_name}] Found {len(npz_files)} NPZ files ({layout})")

    if not npz_files:
        raise FileNotFoundError(f"[{model_name}] no NPZ files under {score_base_dir}")

    rows = []
    for f in npz_files:
        d = np.load(f, allow_pickle=True)
        rows.append({
            "model": model_name,
            "sequence": str(d["seq_str"]),
            "mean_score": float(np.mean(d["score"])),
        })
    return pd.DataFrame(rows)


def get_split_df(df, split_name):
    df = df.copy()
    df["sequence"] = df["sequence"].astype(str).str.strip()
    if split_name == "all":
        return df

    if "set" in df.columns and "validation" in df.columns:
        s = df["set"].astype(str).str.strip().str.lower()
        v = df["validation"].apply(parse_boolish)
        if split_name == "test":
            return df[s == "test"].copy()
        if split_name == "train":
            return df[(s == "train") & (~v)].copy()
        if split_name in ["valid", "val", "validation"]:
            return df[(s == "train") & (v)].copy()

    elif "split" in df.columns:
        s = df["split"].astype(str).str.strip().str.lower()
        if split_name == "train":
            return df[s == "train"].copy()
        if split_name in ["valid", "val", "validation"]:
            return df[s.isin(["valid", "val", "validation"])].copy()
        if split_name == "test":
            return df[s == "test"].copy()

    raise ValueError(f"Unsupported split: {split_name}")


# ============================================================
# CONFUSION MATRIX
# ============================================================
def confusion_at_k(merged, k=None):
    """Predict the K LOWEST-NLL sequences as positive.

    ProteinMPNN's mean_score is a negative log-likelihood, so lower = better.
    k=None uses K = n_pos, where FP == FN so precision == recall == F1.
    """
    n = len(merged)
    n_pos = int(merged["is_positive"].sum())
    if n_pos == 0:
        return None

    k_eff = n_pos if k is None else int(k)
    if k_eff > n:
        return None

    ranked = merged.sort_values("mean_score", ascending=True, kind="mergesort")
    pred = np.zeros(n, dtype=int)
    pred[:k_eff] = 1
    y = ranked["is_positive"].to_numpy()

    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    base = n_pos / n

    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "n": n, "n_pos": n_pos, "k": k_eff, "k_setting": k_label(k),
            "precision": prec, "recall": rec, "f1": f1,
            "base_rate": base, "enrichment": prec / base if base else np.nan}


def draw_panel(ax, cm, title):
    """2x2 grid. Colour by ROW-normalised rate so the huge TN cell
    doesn't wash out everything else."""
    counts = np.array([[cm["tp"], cm["fn"]],
                       [cm["fp"], cm["tn"]]], dtype=float)
    row_tot = counts.sum(axis=1, keepdims=True)
    rates = np.divide(counts, row_tot, out=np.zeros_like(counts), where=row_tot > 0)

    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)

    labels = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i,
                    f"{labels[i][j]}\n{int(counts[i, j]):,}\n({rates[i, j]:.1%})",
                    ha="center", va="center", fontsize=10,
                    color="white" if rates[i, j] > 0.5 else "black")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pred +", "pred −"], fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"true +\n(target {POS_LABEL})", "true −"], fontsize=9)
    ax.set_title(f"{title}\nP={cm['precision']:.4f}  R={cm['recall']:.4f}  "
                 f"F1={cm['f1']:.4f}\nenrich={cm['enrichment']:.2f}×",
                 fontsize=10)
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)


# ============================================================
# MAIN
# ============================================================
def main():
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    if {"sequence", "target"} - set(df.columns):
        raise KeyError("CSV needs 'sequence' and 'target'")

    split_df = get_split_df(df, SPLIT)[["sequence", "target"]].copy()
    split_df["sequence"] = split_df["sequence"].astype(str).str.strip()
    split_df["target"] = split_df["target"].astype(int)

    dup = split_df["sequence"].duplicated().sum()
    if dup:
        print(f"[warn] dropping {dup} duplicate sequences")
        split_df = split_df.drop_duplicates("sequence", keep="first")

    print(f"\nSplit '{SPLIT}': {len(split_df)} sequences")
    print(split_df["target"].value_counts().sort_index().to_string())
    print(f"\nPositive class: target in {{{POS_LABEL}}}")

    # Load every model once, then evaluate at each K.
    loaded = []

    for m in models:
        name = m["name"]
        mdf = load_score_npz_files(m["score_base_dir"], name)
        if mdf.empty:
            print(f"[{name}] no NPZ files, skipping")
            continue

        mdf["sequence"] = mdf["sequence"].astype(str).str.strip()
        merged = mdf.merge(split_df, on="sequence", how="left")
        n_miss = merged["target"].isna().sum()
        print(f"[{name}] matched={len(merged) - n_miss}, missing={n_miss}")

        merged = merged.dropna(subset=["target"]).copy()
        merged["is_positive"] = (
            merged["target"].astype(int).isin(POSITIVE_TARGETS).astype(int)
        )

        # Sanity: median NLL should DECREASE as target increases
        print(f"[{name}] median NLL by target: "
              + str(merged.groupby(merged['target'].astype(int))['mean_score']
                          .median().round(4).to_dict()))

        loaded.append((name, merged))

    if not loaded:
        raise RuntimeError("No models loaded")

    rows = []

    for k in K_VALUES:
        results = []

        for name, merged in loaded:
            cm = confusion_at_k(merged, k=k)
            if cm is None:
                print(f"[{name}] K={k_label(k)}: skipped (no positives or K > n)")
                continue

            results.append((name, cm))
            rows.append({"model": name, "positive_targets": POS_LABEL, **cm})

        if not results:
            continue

        # ---- one figure per K, one panel per model ----
        ncols = len(results)
        fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.8))
        if ncols == 1:
            axes = [axes]

        for ax, (name, cm) in zip(axes, results):
            draw_panel(ax, cm, name)

        k_eff = results[0][1]["k"]
        fig.suptitle(
            f"{EXPERIMENT} ({SPLIT}) — confusion matrices, "
            f"positive = target {{{POS_LABEL}}}, K = {k_label(k)} = {k_eff}   |   "
            f"cells coloured by row rate",
            fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.93])

        out_png = output_dir / f"confusion_matrices_target{POS_TAG}_K{k_label(k)}.png"
        fig.savefig(out_png, dpi=300)
        plt.close(fig)
        print(f"Saved figure -> {out_png}")

    summary = pd.DataFrame(rows)
    summary.to_csv(output_csv, index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n" + "=" * 90)
    print(summary[["model", "k_setting", "k", "tp", "fp", "fn",
                   "precision", "recall", "f1", "enrichment"]].to_string(index=False))
    print(f"\nSaved counts -> {output_csv}")


if __name__ == "__main__":
    main()