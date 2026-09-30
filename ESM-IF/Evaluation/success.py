#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS
# ============================================================
DATASET = "IRED"
BASE_DIR = f"/home/proif/nilufer/ESM_IF/{DATASET}"
SPLIT = "test"
CHAIN = "B"
EXP ="ablation"
# SCORE_FILENAME = "1UA7_A_scores.csv"  # Amylase
SCORE_FILENAME = "5OCM_chain_B_B_scores.csv"     #IRED
# SCORE_FILENAME = "8VHH_A_scores.csv"     #Trbp
# SCORE_FILENAME = "5OMT_A_scores.csv"   #NuCB


models = [
    {"name": "Baseline",    "dir": f"{BASE_DIR}/Baseline/{SPLIT}/chain_{CHAIN}"},
    {"name": "SPPO",        "dir": f"{BASE_DIR}/SPPO_5e-7/{SPLIT}/chain_{CHAIN}"},
    {"name": "FPA",         "dir": f"{BASE_DIR}/FPA/{SPLIT}/chain_{CHAIN}"},
    {"name": "FPA_no_co",   "dir": f"{BASE_DIR}/FPA_no_co/{SPLIT}/chain_{CHAIN}"},
    {"name": "FPA_no_film", "dir": f"{BASE_DIR}/FPA_no_film/{SPLIT}/chain_{CHAIN}"},
    {"name": "CPO",         "dir": f"{BASE_DIR}/FiLM_5e-7/{SPLIT}/chain_{CHAIN}"},
    # {"name": "Case_1_lm_1", "dir": f"{BASE_DIR}/Case_1_lm_1/{SPLIT}/chain_{CHAIN}"},
    # {"name": "Case_1_lm_01", "dir": f"{BASE_DIR}/Case_1_lm_01/{SPLIT}/chain_{CHAIN}"},
    # {"name": "Case_2_lm_1", "dir": f"{BASE_DIR}/Case_2_lm_1/{SPLIT}/chain_{CHAIN}"},
    # {"name": "Case_2_lm_01", "dir": f"{BASE_DIR}/Case_2_lm_01/{SPLIT}/chain_{CHAIN}"},
    # {"name": "Case_3_lm_1", "dir": f"{BASE_DIR}/Case_3_lm_1/{SPLIT}/chain_{CHAIN}"},    
    # {"name": "Case_3_lm_01", "dir": f"{BASE_DIR}/Case_3_lm_01/{SPLIT}/chain_{CHAIN}"},
    # {"name": "Case_3_lm_1_last", "dir": f"{BASE_DIR}/Case_3_lm_1_last/{SPLIT}/chain_{CHAIN}"},
    # {"name": "Case_2_lm_1_last", "dir": f"{BASE_DIR}/Case_2_lm_1_last/{SPLIT}/chain_{CHAIN}"},



]

TOPK_VALUES = [10, 100,176]

# Must be set to the real wild-type activity score for this dataset.
# Required for both Success Rate@K and EF@K.
# ACTIVE_THRESHOLD = 1  #Trbp
ACTIVE_THRESHOLD = -0.0015  #IRED
# ACTIVE_THRESHOLD = 0.155  #Amylase
# ACTIVE_THRESHOLD = 1  #NuCB

output_dir = Path(f"{BASE_DIR}/Top_metrics/{EXP}/{SPLIT}")
PLOT_PATH = output_dir / "topk_ef_ndcg_summary_success_1.png"


# ============================================================
# LOADING
# ============================================================
def parse_seqid(seqid):
    """'test_1536_target_0.00693...' -> ('test_1536', 0.00693...)"""
    s = str(seqid).strip()
    if "_target_" not in s:
        return s, np.nan
    head, tgt = s.rsplit("_target_", 1)
    try:
        return head, float(tgt)
    except ValueError:
        return head, np.nan


def load_model_scores(model):
    path = Path(model["dir"]) / SCORE_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"[{model['name']}] not found: {path}")

    df = pd.read_csv(path)
    for col in ("seqid", "log_likelihood"):
        if col not in df.columns:
            raise KeyError(f"'{col}' missing in {path}. Got: {list(df.columns)}")

    parsed = df["seqid"].apply(parse_seqid)
    df["seq_key"] = [p[0] for p in parsed]
    df["target"] = [p[1] for p in parsed]
    df["model"] = model["name"]

    n_bad = df["target"].isna().sum()
    if n_bad:
        print(f"[{model['name']}] {n_bad} rows with unparseable target -> dropped")
        df = df.dropna(subset=["target"])

    n_before = len(df)
    df = df.drop_duplicates("seq_key", keep="first")
    if len(df) < n_before:
        print(f"[{model['name']}] dropped {n_before - len(df)} duplicate seqids")

    print(f"[{model['name']}] {len(df)} scored sequences  ({path})")
    return df[["model", "seq_key", "target", "log_likelihood"]]


# ============================================================
# METRICS
# ============================================================
# ESM-IF log_likelihood: HIGHER = better -> rank descending.

def compute_success_rate_at_k(mdf, k, active_threshold):
    """Success Rate@K: the percentage of the model's top-K sequences whose
    activity exceeds the wild-type threshold.

    This is the raw hit rate; EF@K is the same quantity divided by the pool's
    base rate. Unlike a top-K-vs-top-K overlap it never forms a "true top-K"
    set, so it is unaffected by ties in the target values.
    """
    n = len(mdf)
    if k > n:
        return None

    top_k = mdf.sort_values("log_likelihood", ascending=False, kind="mergesort").head(k)
    n_active_in_topk = (top_k["target"] > active_threshold).sum()

    return 100.0 * n_active_in_topk / k


def compute_ef_at_k(mdf, k, active_threshold):
    """
    Enrichment Factor at K.
    EF@K = (fraction of actives in model's top-K) / (fraction of actives in
    the full pool). "Active" = target > active_threshold.
    """
    n = len(mdf)
    if k > n:
        return None

    n_active_total = (mdf["target"] > active_threshold).sum()
    if n_active_total == 0:
        return None

    top_k = mdf.sort_values("log_likelihood", ascending=False, kind="mergesort").head(k)
    n_active_in_topk = (top_k["target"] > active_threshold).sum()

    hit_rate_topk = n_active_in_topk / k
    hit_rate_overall = n_active_total / n

    return hit_rate_topk / hit_rate_overall


def compute_ndcg_at_k(mdf, k, relevance_col="target_relevance"):
    """
    NDCG@K using a non-negative relevance column (pre-shifted in main()).
    Predicted order: log_likelihood descending. Ideal order: relevance descending.
    """
    n = len(mdf)
    if k > n:
        return None

    pred_top_k = mdf.sort_values("log_likelihood", ascending=False, kind="mergesort").head(k)
    rel_pred = pred_top_k[relevance_col].to_numpy()

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(rel_pred * discounts))

    ideal_top_k = mdf.sort_values(relevance_col, ascending=False, kind="mergesort").head(k)
    rel_ideal = ideal_top_k[relevance_col].to_numpy()
    idcg = float(np.sum(rel_ideal * discounts))

    return dcg / idcg if idcg > 0 else None


def compute_correlations(mdf):
    """Pearson and Spearman between target and log_likelihood.

    ESM-IF's log_likelihood is higher = better, so a model that ranks
    correctly gives a POSITIVE correlation. No sign flip is needed here
    (unlike the ProteinMPNN script, where mean_score is an NLL).
    """
    if len(mdf) < 3:
        return None, None

    pearson = mdf["target"].corr(mdf["log_likelihood"], method="pearson")
    spearman = mdf["target"].corr(mdf["log_likelihood"], method="spearman")

    return (float(pearson) if pd.notna(pearson) else None,
            float(spearman) if pd.notna(spearman) else None)


# ============================================================
# PLOT (single figure, single output file, 3 panels)
# ============================================================
def plot_summary(summary_df, model_order, output_path, base_rate=None):
    metrics = [
        ("SuccessRate@K", "Success Rate @K (%)"),
        ("EF@K", "Enrichment Factor"),
        ("NDCG@K", "NDCG"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(max(14, 3.2 * len(model_order)), 5.5))

    x = np.arange(len(model_order))
    width = 0.8 / len(TOPK_VALUES)

    for ax, (metric_col, ylabel) in zip(axes, metrics):
        for i, k in enumerate(TOPK_VALUES):
            kdf = summary_df[summary_df["k"] == k]
            vals = []
            for nm in model_order:
                row = kdf[kdf["model"] == nm]
                vals.append(row.iloc[0][metric_col] if not row.empty else np.nan)

            pos = x + (i - (len(TOPK_VALUES) - 1) / 2) * width
            bars = ax.bar(pos, vals, width, label=f"K={k}")

            for bar, v in zip(bars, vals):
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{v:.1f}" if metric_col == "SuccessRate@K" else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7, rotation=90,
                )

        ax.set_title(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(model_order, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.3)

    # Random-selection reference lines: success rate at chance, and EF = 1.
    if base_rate is not None:
        axes[0].axhline(base_rate, ls="--", c="grey", lw=1,
                        label=f"random ({base_rate:.1f}%)")
        axes[0].legend(fontsize=7, loc="upper left")
    axes[1].axhline(1.0, ls="--", c="grey", lw=1)

    # --- correlations, annotated once per model on the first panel ---
    # Headroom so the text doesn't overlap the rotated bar labels.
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
    fig.suptitle(f"ESM-IF {SPLIT}: Success Rate / EF@K / NDCG@K "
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
            "score for this dataset before running. Required for EF@K."
        )

    frames = [load_model_scores(m) for m in models]
    scored = pd.concat(frames, ignore_index=True)

    # Global relevance shift for NDCG (handles negative targets), matching
    # the ProteinMPNN-side script: one constant shift across the whole pool,
    # so rank order and relative gaps are preserved, EF@K unaffected.
    global_min_target = scored["target"].min()
    if global_min_target < 0:
        print(
            f"[INFO] Negative target values detected (min={global_min_target:.4f}). "
            f"Shifting all targets by {-global_min_target:.4f} for NDCG relevance."
        )
    scored["target_relevance"] = scored["target"] - global_min_target

    model_order = [m["name"] for m in models if (scored["model"] == m["name"]).any()]

    # Success Rate@K is only interpretable against the pool's base rate,
    # which is what EF@K divides by.
    first_mdf = scored[scored["model"] == model_order[0]]
    n_active = int((first_mdf["target"] > ACTIVE_THRESHOLD).sum())
    base_rate = 100.0 * n_active / len(first_mdf)
    print(f"\n[INFO] Active threshold = {ACTIVE_THRESHOLD} | "
          f"{n_active}/{len(first_mdf)} actives | base rate = {base_rate:.2f}%")

    rows = []
    corr_rows = []

    for m in models:
        mdf = scored[scored["model"] == m["name"]]
        if mdf.empty:
            continue

        pearson, spearman = compute_correlations(mdf)
        corr_rows.append({
            "model": m["name"],
            "n": len(mdf),
            "pearson": pearson,
            "spearman": spearman,
        })

        for k in TOPK_VALUES:
            success = compute_success_rate_at_k(mdf, k, ACTIVE_THRESHOLD)
            ef = compute_ef_at_k(mdf, k, ACTIVE_THRESHOLD)
            ndcg = compute_ndcg_at_k(mdf, k)

            if success is None and ef is None and ndcg is None:
                print(f"Skipping {m['name']} K={k}: not enough rows")
                continue

            rows.append({
                "model": m["name"],
                "k": k,
                "SuccessRate@K": success,
                "EF@K": ef,
                "NDCG@K": ndcg,
                "base_rate": base_rate,
                "pearson": pearson,
                "spearman": spearman,
            })

    summary_df = pd.DataFrame(rows)
    corr_df = pd.DataFrame(corr_rows)

    plot_summary(summary_df, model_order, PLOT_PATH, base_rate=base_rate)

    pd.set_option("display.width", 200)

    print("\n" + "=" * 78)
    print("Rank correlation: target vs log_likelihood (higher = better)")
    print("=" * 78)
    print(corr_df.round(4).to_string(index=False))

    print("\n" + "=" * 78)
    print(f"Summary (Success Rate@K vs random baseline of {base_rate:.2f}%):")
    print("=" * 78)
    print(summary_df.to_string(index=False))

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_dir / "topk_ef_ndcg_summary.csv", index=False)
    corr_df.to_csv(output_dir / "correlations.csv", index=False)
    print(f"\nSaved summary CSV: {output_dir / 'topk_ef_ndcg_summary.csv'}")
    print(f"Saved correlations CSV: {output_dir / 'correlations.csv'}")


if __name__ == "__main__":
    main()