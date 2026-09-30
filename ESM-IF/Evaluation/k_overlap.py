#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS
# ============================================================
DATASET = "Trbp"
BASE_DIR = f"/home/proif/nilufer/ESM_IF/{DATASET}"
SPLIT = "test"
CHAIN = "A"
# SCORE_FILENAME = "1UA7_A_scores.csv"  # Amylase
# SCORE_FILENAME = "5OCM_chain_B_B_scores.csv"     #IRED
SCORE_FILENAME = "8VHH_A_scores.csv"  # Trbp


models = [
    {"name": "Baseline",         "dir": f"{BASE_DIR}/Baseline/{SPLIT}/chain_{CHAIN}"},
    {"name": "WT_neg_FiLM",      "dir": f"{BASE_DIR}/WT_neg_FiLM/{SPLIT}/chain_{CHAIN}"},
    {"name": "WT_neg_FiLM_1e-6","dir": f"{BASE_DIR}/WT_neg_FiLM_1e-6/{SPLIT}/chain_{CHAIN}"},
    {"name": "Act_neg_FiLM",     "dir": f"{BASE_DIR}/Act_neg_FiLM/{SPLIT}/chain_{CHAIN}"},
    {"name": "Act_neg_FiLM_1e-6","dir": f"{BASE_DIR}/Act_neg_FiLM_1e-6/{SPLIT}/chain_{CHAIN}"},
    {"name": "Act_neg_FiLM_5e-7","dir": f"{BASE_DIR}/Act_neg_FiLM_5e-7/{SPLIT}/chain_{CHAIN}"},
    {"name": "WT_neg_FiLM_5e-7", "dir": f"{BASE_DIR}/WT_neg_FiLM_5e-7/{SPLIT}/chain_{CHAIN}"},

    # add more here
]
#IRED
# models = [
#     {"name": "Baseline",         "dir": f"{BASE_DIR}/Baseline/{SPLIT}/chain_{CHAIN}"},
#     {"name": "FiLM",             "dir": f"{BASE_DIR}/FiLM/{SPLIT}/chain_{CHAIN}"},
#     {"name": "FiLM_5e-7",        "dir": f"{BASE_DIR}/FiLM_5e-7/{SPLIT}/chain_{CHAIN}"}
    
#     # add more here
# ]


models = [
    {"name": "Baseline",         "dir": f"{BASE_DIR}/Baseline/{SPLIT}/chain_{CHAIN}"},
    {"name": "FiLM_Act_neg_1e-6", "dir": f"{BASE_DIR}/FiLM_Act_neg_1e-6/{SPLIT}/chain_{CHAIN}"},
    {"name": "FiLM_Act_neg_5e-7", "dir": f"{BASE_DIR}/FiLM_Act_neg_5e-7/{SPLIT}/chain_{CHAIN}"},
    
    # add more here
]

TOPK_VALUES = [10, 100, 500, 1000]

# Positives for TP counting: top-N (or bottom-N) by experimental target.
# None -> use k itself, so the positive set grows with k.
N_POS = None

output_dir = Path(f"{BASE_DIR}/k_analysis/{SPLIT}")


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
def compute_metrics(mdf, k, n_pos, mode):
    """ESM-IF log_likelihood: HIGHER = better.

    top    -> best  by target  vs  highest log_likelihood
    bottom -> worst by target  vs  lowest  log_likelihood
    """
    n = len(mdf)
    if k > n or n_pos > n:
        return None

    if mode == "top":
        ranked = mdf.sort_values("log_likelihood", ascending=False, kind="mergesort")
        truth  = mdf.sort_values("target",         ascending=False, kind="mergesort")
    elif mode == "bottom":
        ranked = mdf.sort_values("log_likelihood", ascending=True, kind="mergesort")
        truth  = mdf.sort_values("target",         ascending=True, kind="mergesort")
    else:
        raise ValueError(f"Unknown mode: {mode}")

    model_k  = set(ranked.head(k)["seq_key"])
    target_k = set(truth.head(k)["seq_key"])

    # Overlap: breaks ties arbitrarily when targets are tied at the cut.
    overlap = len(model_k & target_k)

    # TP: model's k against the true positive SET (no tie-break inside model_k).
    true_pos = set(truth.head(n_pos)["seq_key"])
    tp = len(model_k & true_pos)

    precision = tp / k
    recall = tp / max(n_pos, 1)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    base = n_pos / n

    # How many rows sit exactly at the target cut value -> tie fragility
    cut_val = truth["target"].iloc[n_pos - 1]
    n_at_cut = int((mdf["target"] == cut_val).sum())

    return {
        "mode": mode, "k": k, "n": n, "n_pos": n_pos,
        "overlap_count": overlap, "overlap_fraction": overlap / k,
        "tp": tp, "precision": precision, "recall": recall, "f1": f1,
        "baseline_precision": base,
        "enrichment": precision / base if base else np.nan,
        "n_tied_at_cut": n_at_cut,
        "pearson": mdf["target"].corr(mdf["log_likelihood"], method="pearson"),
        "spearman": mdf["target"].corr(mdf["log_likelihood"], method="spearman"),
    }


# ============================================================
# PLOT
# ============================================================
def plot_mode(summary, mode, output_dir):
    sdf = summary[summary["mode"] == mode]
    if sdf.empty:
        print(f"No data for mode={mode}, skipping plot.")
        return

    names = [m["name"] for m in models if (sdf["model"] == m["name"]).any()]
    x = np.arange(len(names))
    width = 0.8 / len(TOPK_VALUES)

    fig, ax = plt.subplots(figsize=(max(9, 2.4 * len(names)), 6))

    ymax = 1.0
    for i, k in enumerate(TOPK_VALUES):
        kdf = sdf[sdf["k"] == k]
        vals, labels = [], []
        for nm in names:
            row = kdf[kdf["model"] == nm]
            if row.empty:
                vals.append(np.nan)
                labels.append("")
            else:
                v = int(row.iloc[0]["tp"])
                vals.append(v)
                labels.append(f"{v}/{k}")
                ymax = max(ymax, v)

        pos = x + (i - (len(TOPK_VALUES) - 1) / 2) * width
        bars = ax.bar(pos, vals, width, label=f"K={k}")
        for b, lab in zip(bars, labels):
            if lab and not np.isnan(b.get_height()):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                        lab, ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_ylim(0, ymax * 1.35)

    # correlations once per model
    for i, nm in enumerate(names):
        r = sdf[sdf["model"] == nm].iloc[0]
        ax.text(x[i], ymax * 1.30,
                f"p={r['pearson']:.3f}\ns={r['spearman']:.3f}",
                ha="center", va="top", fontsize=8, fontweight="bold")

    label = "highest" if mode == "top" else "lowest"
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel(f"True {mode}-K overlap count")
    ax.set_title(f"ESM-IF {SPLIT}: {mode}-K retrieval overlap "
                 )
    ax.legend(title="K")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out = output_dir / f"{mode}k_retrieval.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print(f"Saved plot: {out}")


# ============================================================
# MAIN
# ============================================================
def main():
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = [load_model_scores(m) for m in models]
    scored = pd.concat(frames, ignore_index=True)
    scored.to_csv(output_dir / "all_model_scores.csv", index=False)

    # Sanity: log-likelihood should INCREASE with target
    print("\nMean log_likelihood by target quartile (should increase 0 -> 3):")
    tmp = scored.copy()
    tmp["q"] = pd.qcut(tmp["target"], 4, labels=False, duplicates="drop")
    print(tmp.groupby(["model", "q"])["log_likelihood"].mean().unstack().to_string())

    # Tie warning: a large block at the minimum makes bottom-K unreliable
    one = scored[scored["model"] == models[0]["name"]]
    n_min = int((one["target"] == one["target"].min()).sum())
    n_max = int((one["target"] == one["target"].max()).sum())
    print(f"\nTies: {n_min} sequences at min target, {n_max} at max target "
          f"(of {len(one)})")
    if n_min > min(TOPK_VALUES):
        print("[warn] bottom-K cuts inside a tie block for small K — "
              "read 'n_tied_at_cut' in the summary")

    rows = []
    for m in models:
        mdf = scored[scored["model"] == m["name"]]
        if mdf.empty:
            continue
        for mode in ("top", "bottom"):
            for k in TOPK_VALUES:
                n_pos = N_POS if N_POS is not None else k
                r = compute_metrics(mdf, k, n_pos, mode)
                if r:
                    r["model"] = m["name"]
                    rows.append(r)

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "topk_bottomk_summary.csv", index=False)

    plot_mode(summary, "top", output_dir)
    plot_mode(summary, "bottom", output_dir)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)

    for mode in ("top", "bottom"):
        print("\n" + "=" * 90)
        print(f"{mode.upper()}-K")
        print("=" * 90)
        print(summary[summary["mode"] == mode][
            ["model", "k", "tp", "overlap_count", "precision", "recall",
             "f1", "enrichment", "n_tied_at_cut", "spearman","pearson"]
        ].to_string(index=False))

    print(f"\nOutputs -> {output_dir}")


if __name__ == "__main__":
    main()