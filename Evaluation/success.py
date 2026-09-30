#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# USER SETTINGS
# ============================================================
DATASET ="NuCB"
# input_csv = "/dapustor/nilufer/ProteinMPNN/flip2_data/csvs/imine_reductase_two_to_many.csv"  # IRED
input_csv = "/dapustor/nilufer/ProteinMPNN/NuCB/csvs/base_two_to_many.csv"  # NuCB
# input_csv = "/dapustor/nilufer/ProteinMPNN/Trbp/csvs/base_two_to_many.csv"    # Trbp
# input_csv = "/dapustor/nilufer/ProteinMPNN/Amylase/csvs/base_two_to_many.csv"  # Amylase

EXPERIMENT = "Case_2"
SPLIT = "test"
SCORE_SPLIT = "Test"
split_to_analyze = SPLIT


# NuCB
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
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/old/FPA_no_real_neg/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "FPA_no_co",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/old/FPA_no_co/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "FPA_no_film",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/old/FPA_real_neg/{SCORE_SPLIT}_Score_Inference",
    # },
    {
        "name": "CPO",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/CPO_paper/{SCORE_SPLIT}_Score_Inference",
    },
    # {
    #     "name": "Case_3_lambda_1",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_lm_1/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "Case_3_lambda_05",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_lm_05/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "Case_3_lambda_01",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_lm_01/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "Case_3_lambda_1_last",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_lm_1_epoch_last/{SCORE_SPLIT}_Score_Inference",
    # },
    # {
    #     "name": "Case_3_lambda_01_last",
    #     "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_3_lm_01_epoch_last/{SCORE_SPLIT}_Score_Inference",
    # },

    {
        "name": "Case_2_lambda_1",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_2_lm_1/{SCORE_SPLIT}_Score_Inference",
    },
    {
        "name": "Case_2_lambda_05",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_2_lm_05/{SCORE_SPLIT}_Score_Inference",
    },
    {
        "name": "Case_2_lambda_01",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_2_lm_01/{SCORE_SPLIT}_Score_Inference",
    },
    {
        "name": "Case_2_lambda_1_last",
        "score_base_dir": f"/dapustor/nilufer/ProteinMPNN/New_training/NuCB_Inference/Case_2_lm_1_epoch_last/{SCORE_SPLIT}_Score_Inference",
    },

]



output_dir = Path(
    f"/dapustor/nilufer/ProteinMPNN/New_training/{DATASET}_Inference/Top_metrics/{EXPERIMENT}/{SPLIT}"
)
PLOT_PATH = output_dir / "topk_ef_ndcg_summary_success_1.png"
SUMMARY_CSV_PATH = output_dir / "topk_ef_ndcg_summary.csv"

topk_values = [10, 100,176]

# --- "active" definition for Success Rate@K and EF@K ---
# Must be set explicitly per dataset: the true wild-type activity score for
# THIS dataset. A quantile guess does not match the "exceeds wild-type"
# definition, so the script raises an error if this is left as None.

# ACTIVE_THRESHOLD = 0.155  # Amylase wild-type activity score
ACTIVE_THRESHOLD = 1  # NuCB
# ACTIVE_THRESHOLD = 1  # Trbp
# ACTIVE_THRESHOLD = -0.0015  # IRED


def parse_boolish(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    return value in {"true", "1", "yes", "y", "t"}


def load_score_npz_files(score_base_dir, model_name):
    score_base_dir = Path(score_base_dir)

    npz_files = sorted(score_base_dir.glob("score_only/*_fasta_*.npz"))
    layout = "flat"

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

    elif "split" in df.columns:
        split_col = df["split"].astype(str).str.strip().str.lower()

        if split_name == "train":
            return df[split_col == "train"].copy()
        if split_name in ["valid", "val", "validation"]:
            return df[split_col.isin(["valid", "val", "validation"])].copy()
        if split_name == "test":
            return df[split_col == "test"].copy()

    raise ValueError(f"Unknown or unsupported split: {split_name}")


# ============================================================
# METRICS
# ============================================================
# ProteinMPNN mean_score is NLL: LOWER = better -> rank ascending.

def compute_success_rate_at_k(model_df, k, active_threshold):
    """Success Rate@K: the percentage of the model's top-K sequences whose
    activity exceeds the wild-type threshold.

    This is the raw hit rate; EF@K is the same quantity divided by the pool's
    base rate. Unlike a top-K-vs-top-K overlap it never forms a "true top-K"
    set, so it is unaffected by ties in the target values.
    """
    n = len(model_df)
    if k > n:
        return None

    top_k = model_df.sort_values("mean_score", ascending=True, kind="mergesort").head(k)
    n_active_in_topk = (top_k["target"] > active_threshold).sum()

    return 100.0 * n_active_in_topk / k


def compute_n_active_at_k(model_df, k, active_threshold):
    """Raw count of actives in the model's top-K. Reported alongside the rate
    because with few actives a single hit moves the percentage a long way."""
    n = len(model_df)
    if k > n:
        return None

    top_k = model_df.sort_values("mean_score", ascending=True, kind="mergesort").head(k)
    return int((top_k["target"] > active_threshold).sum())


def compute_ef_at_k(model_df, k, active_threshold):
    """
    Enrichment Factor at K.

    EF@K = (fraction of actives found in the model's top-K) / (fraction of
    actives in the full pool).

    "Active" = target > active_threshold (raw target, unshifted). Ranking is
    by mean_score ascending (lower NLL = model prefers this sequence).
    """
    n_total = len(model_df)
    if n_total < k:
        return None

    n_active_total = (model_df["target"] > active_threshold).sum()
    if n_active_total == 0:
        return None

    top_k = model_df.sort_values("mean_score", ascending=True, kind="mergesort").head(k)
    n_active_in_topk = (top_k["target"] > active_threshold).sum()

    hit_rate_topk = n_active_in_topk / k
    hit_rate_overall = n_active_total / n_total

    return hit_rate_topk / hit_rate_overall


def compute_ndcg_at_k(model_df, k, relevance_col="target_relevance"):
    """
    NDCG@K, using a non-negative relevance column as graded relevance.

    `relevance_col` must already be shifted to be >= 0 (see main(): shifted
    by the global minimum target across the whole pool, so rank order and
    relative gaps between sequences are preserved -- only the zero-point
    changes). Predicted order: mean_score ascending. Ideal order: relevance
    descending.
    """
    n = len(model_df)
    if k > n:
        return None

    pred_top_k = model_df.sort_values("mean_score", ascending=True, kind="mergesort").head(k)
    rel_pred = pred_top_k[relevance_col].to_numpy()

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel_pred * discounts))

    ideal_top_k = model_df.sort_values(relevance_col, ascending=False, kind="mergesort").head(k)
    rel_ideal = ideal_top_k[relevance_col].to_numpy()
    idcg = float(np.sum(rel_ideal * discounts))

    return dcg / idcg if idcg > 0 else None


def compute_correlations(model_df):
    """Pearson and Spearman between target and mean_score.

    ProteinMPNN's mean_score is an NLL (lower = better), so a model that
    ranks correctly gives a NEGATIVE correlation with target. The sign is
    flipped here so that HIGHER = better, matching the other metrics.
    """
    if len(model_df) < 3:
        return None, None

    pearson = model_df["target"].corr(model_df["mean_score"], method="pearson")
    spearman = model_df["target"].corr(model_df["mean_score"], method="spearman")

    pearson = -pearson if pd.notna(pearson) else None
    spearman = -spearman if pd.notna(spearman) else None

    return pearson, spearman


# ============================================================
# PLOT (single figure, single output file, 3 panels)
# ============================================================

def plot_summary(summary_df, model_order, output_path, base_rate=None, ef_ceiling=None):
    metrics = [
        ("SuccessRate@K", "Success Rate @K (%)"),
        ("EF@K", "Enrichment Factor"),
        ("NDCG@K", "NDCG"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(max(14, 3.2 * len(model_order)), 5.5))

    x = np.arange(len(model_order))
    width = 0.8 / len(topk_values)

    for ax, (metric_col, ylabel) in zip(axes, metrics):
        for i, k in enumerate(topk_values):
            kdf = summary_df[summary_df["k"] == k]
            vals = []
            for nm in model_order:
                row = kdf[kdf["model"] == nm]
                vals.append(row.iloc[0][metric_col] if not row.empty else np.nan)

            pos = x + (i - (len(topk_values) - 1) / 2) * width
            bars = ax.bar(pos, vals, width, label=f"K={k}")

            for bar, v in zip(bars, vals):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{v:.1f}" if metric_col == "SuccessRate@K" else f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7, rotation=90,
                )

        ax.set_title(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(model_order, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.3)

    # Reference lines: random selection, and the ceiling EF can reach.
    if base_rate is not None:
        axes[0].axhline(base_rate, ls="--", c="grey", lw=1,
                        label=f"random ({base_rate:.2f}%)")
        axes[0].legend(fontsize=7, loc="upper left")

    axes[1].axhline(1.0, ls="--", c="grey", lw=1)
    if ef_ceiling is not None:
        axes[1].axhline(ef_ceiling, ls=":", c="red", lw=1,
                        label=f"max ({ef_ceiling:.0f})")
        axes[1].legend(fontsize=7, loc="upper left")

    # --- correlations, annotated once per model on the first panel ---
    # Headroom so the text doesn't overlap the bar value labels.
    y0, y1 = axes[0].get_ylim()
    axes[0].set_ylim(y0, y1 * 1.25)

    if "pearson" in summary_df.columns:
        for i, nm in enumerate(model_order):
            row = summary_df[summary_df["model"] == nm]
            if row.empty:
                continue
            p = row.iloc[0]["pearson"]
            s = row.iloc[0]["spearman"]
            if pd.isna(p) or pd.isna(s):
                continue
            axes[0].text(
                x[i], axes[0].get_ylim()[1] * 0.97,
                f"p={p:.3f}\ns={s:.3f}",
                ha="center", va="top", fontsize=7, fontweight="bold",
            )

    axes[0].set_ylabel("Value")
    axes[-1].legend(title="K")
    fig.suptitle(f"ProteinMPNN {SPLIT}: Success Rate / EF@K / NDCG@K "
                 f"(retrieval of variants above wild-type activity)")
    fig.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    if ACTIVE_THRESHOLD is None:
        raise ValueError(
            "ACTIVE_THRESHOLD must be set to the real wild-type activity "
            "score for this dataset before running."
        )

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
        model_df = load_score_npz_files(model["score_base_dir"], model["name"])
        model_df["sequence"] = model_df["sequence"].astype(str).str.strip()

        merged = model_df.merge(split_df, on="sequence", how="left")

        missing_targets = merged["target"].isna().sum()
        print(
            f"[{model['name']}] matched={len(merged) - missing_targets}, "
            f"missing_target={missing_targets}"
        )

        merged = merged.dropna(subset=["target"]).copy()
        all_model_scores.append(merged)

    scored_df = pd.concat(all_model_scores, ignore_index=True)

    # --- Handle negative targets for NDCG ---
    # Shift ALL targets by the same global constant (min target across the
    # whole pool, over all models), so relevance becomes >= 0 while rank
    # order and relative gaps between sequences are preserved. EF@K and
    # Success Rate@K are unaffected, since they compare raw target values.
    global_min_target = scored_df["target"].min()
    if global_min_target < 0:
        print(
            f"[INFO] Negative target values detected (min={global_min_target:.4f}). "
            f"Shifting all targets by {-global_min_target:.4f} for NDCG relevance "
            f"(Success Rate and EF@K are unaffected)."
        )
    scored_df["target_relevance"] = scored_df["target"] - global_min_target

    model_order = [m["name"] for m in models if (scored_df["model"] == m["name"]).any()]

    # Success Rate@K is only interpretable against the pool's base rate,
    # which is exactly what EF@K divides by.
    first_df = scored_df[scored_df["model"] == model_order[0]]
    n_active = int((first_df["target"] > ACTIVE_THRESHOLD).sum())
    n_total = len(first_df)
    base_rate = 100.0 * n_active / n_total
    ef_ceiling = (n_total / n_active) if n_active > 0 else None

    print(f"\n[INFO] Active threshold = {ACTIVE_THRESHOLD} | "
          f"{n_active}/{n_total} actives | base rate = {base_rate:.4f}% | "
          f"EF ceiling = {ef_ceiling:.2f}" if ef_ceiling else "")

    rows = []
    corr_rows = []

    for model in models:
        model_name = model["name"]
        model_df = scored_df[scored_df["model"] == model_name]
        if model_df.empty:
            continue

        pearson, spearman = compute_correlations(model_df)
        corr_rows.append({
            "model": model_name,
            "n": len(model_df),
            "pearson": pearson,
            "spearman": spearman,
        })

        for k in topk_values:
            success = compute_success_rate_at_k(model_df, k, ACTIVE_THRESHOLD)
            n_hits = compute_n_active_at_k(model_df, k, ACTIVE_THRESHOLD)
            ef = compute_ef_at_k(model_df, k, ACTIVE_THRESHOLD)
            ndcg = compute_ndcg_at_k(model_df, k)

            if success is None and ef is None and ndcg is None:
                print(f"Skipping {model_name} K={k}: not enough rows")
                continue

            rows.append({
                "model": model_name,
                "k": k,
                "SuccessRate@K": success,
                "n_active_in_topk": n_hits,
                "EF@K": ef,
                "NDCG@K": ndcg,
                "base_rate": base_rate,
                "n_active_total": n_active,
                "pearson": pearson,
                "spearman": spearman,
            })

    summary_df = pd.DataFrame(rows)
    corr_df = pd.DataFrame(corr_rows)

    pd.set_option("display.width", 220)

    print("\n" + "=" * 90)
    print("Rank correlation with target (sign flipped: higher = better)")
    print("=" * 90)
    print(corr_df.round(4).to_string(index=False))

    print("\n" + "=" * 90)
    print(f"Summary (Success Rate@K vs random baseline of {base_rate:.4f}%):")
    print("=" * 90)
    print(summary_df[["model", "k", "SuccessRate@K", "n_active_in_topk",
                      "EF@K", "NDCG@K"]].to_string(index=False))
    print(f"\n[CHECK] global_min_target for this run = {global_min_target}")

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)
    corr_df.to_csv(output_dir / "correlations.csv", index=False)
    print(f"Saved summary CSV: {SUMMARY_CSV_PATH}")
    print(f"Saved correlations CSV: {output_dir / 'correlations.csv'}")

    plot_summary(summary_df, model_order, PLOT_PATH,
                 base_rate=base_rate, ef_ceiling=ef_ceiling)


if __name__ == "__main__":
    main()