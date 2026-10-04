#!/usr/bin/env python3
"""
Summarise ESM-IF sampling runs: sequence recovery and native-sequence perplexity,
restricted to the chains listed in the test-set JSON.

Expects, per model and split:
    <BASE_DIR>/<model>/<split>/sampled_sequences/<model>/<model>_T<temp>.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS
# ============================================================
BASE_DIR = Path("/home/proif/nilufer/ESM_IF/Sampling")

TEST_JSON = "/home/proif/nilufer/ESM_IF/Sampling/test.json"
SPLIT_KEY = "test"

MODELS = [
    "Baseline",
    "Amylase_wt_neg_lr_5e-7",
    "IRED_FiLm_5e-7",
    "Trbp_FiLm_1e-6",
    "Nucb_Act_neg_pos_th_2",
    "Nucb_Case_3_lm_1_last"
    # add more model names here
]
SPLITS = ["Single", "Multi"]
TEMP = "0.1"

# "mean_recovery" averages over samples per structure (fair across runs with
# different --sample_n_seq). "best_recovery" is a max, so it grows with the
# sample count and is not comparable between runs.
RECOVERY_COL = "mean_recovery"

OUT_DIR = BASE_DIR / "summary"

ALLOWED_IDS = None          # populated in main()


# ============================================================
# TEST-SET FILTER
# ============================================================
def normalise_id(seq_id):
    """'1AKH_B' or '1akh.B' -> '1akh_B'.

    The PDB part is lowercased; the chain letter is NOT, because chain IDs
    are case-sensitive in the PDB format ('A' and 'a' are different chains).
    """
    s = str(seq_id).strip().replace(".", "_")
    if "_" in s:
        pdb, chain = s.rsplit("_", 1)
        return f"{pdb.lower()}_{chain}"
    return s.lower()


def load_allowed_ids(json_path, split_key):
    with open(json_path) as f:
        data = json.load(f)

    if split_key not in data:
        raise KeyError(f"'{split_key}' not in JSON. Keys: {list(data.keys())}")

    allowed = {normalise_id(e) for e in data[split_key]}
    print(f"Test set: {len(data[split_key])} entries -> {len(allowed)} unique chains")
    return allowed


# ============================================================
# LOADING
# ============================================================
def find_csv(model, split):
    """Locate the sampling CSV, tolerating small layout differences."""
    root = BASE_DIR / model / split / "sampled_sequences"

    for c in (root / model / f"{model}_T{TEMP}.csv",
              root / f"{model}_T{TEMP}.csv"):
        if c.exists():
            return c

    hits = sorted(root.glob(f"**/*_T{TEMP}.csv")) if root.exists() else []
    return hits[0] if hits else None


def load_run(model, split):
    path = find_csv(model, split)
    if path is None:
        print(f"[warn] [{model}/{split}] no CSV under "
              f"{BASE_DIR / model / split / 'sampled_sequences'}")
        return pd.DataFrame()

    df = pd.read_csv(path)

    missing = {RECOVERY_COL, "perplexity", "Sequence_ID"} - set(df.columns)
    if missing:
        raise KeyError(f"[{model}/{split}] missing columns {missing} in {path}")

    keep = [c for c in ["Sequence_ID", "length", RECOVERY_COL, "perplexity",
                        "loglikelihood", "n_samples"] if c in df.columns]
    df = df[keep].copy()

    n_before = len(df)

    # Sampling generated every chain of every PDB; keep only the chains
    # that are actually part of the benchmark.
    if ALLOWED_IDS is not None:
        df["norm_id"] = df["Sequence_ID"].apply(normalise_id)
        df = df[df["norm_id"].isin(ALLOWED_IDS)].copy()

    df["model"] = model
    df["split"] = split

    print(f"[{model}/{split}] {n_before} chains sampled -> {len(df)} in test set "
          f"({path})")

    if n_before > 0 and len(df) == 0:
        print(f"  [warn] nothing matched. CSV IDs look like "
              f"{pd.read_csv(path)['Sequence_ID'].head(3).tolist()}, "
              f"JSON IDs look like {sorted(ALLOWED_IDS)[:3]}")

    return df


# ============================================================
# PLOT
# ============================================================
def plot_summary(agg, out_path):
    names = [m for m in MODELS if (agg["model"] == m).any()]
    if not names:
        print("Nothing to plot")
        return

    x = np.arange(len(names))
    width = 0.8 / len(SPLITS)

    fig, axes = plt.subplots(1, 2, figsize=(max(11, 3.2 * len(names)), 5.5))

    panels = [
        (RECOVERY_COL, "Sequence recovery", axes[0], "Recovery"),
        ("perplexity", "Native-sequence perplexity", axes[1], "Perplexity"),
    ]

    for col, title, ax, ylabel in panels:
        for i, split in enumerate(SPLITS):
            vals, errs = [], []
            for nm in names:
                row = agg[(agg["model"] == nm) & (agg["split"] == split)]
                if row.empty:
                    vals.append(np.nan)
                    errs.append(0.0)
                else:
                    vals.append(float(row.iloc[0][f"{col}_mean"]))
                    errs.append(float(row.iloc[0][f"{col}_sem"]))

            pos = x + (i - (len(SPLITS) - 1) / 2) * width
            bars = ax.bar(pos, vals, width, yerr=errs, capsize=4, label=split)

            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                            f"{v:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Split", fontsize=9)

    fig.suptitle(f"ESM-IF sampling at T={TEMP}  |  test-set chains only  |  "
                 f"error bars = SEM across chains", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


# ============================================================
# MAIN
# ============================================================
def main():
    global ALLOWED_IDS

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ALLOWED_IDS = load_allowed_ids(TEST_JSON, SPLIT_KEY)

    frames = [load_run(m, s) for m in MODELS for s in SPLITS]
    frames = [f for f in frames if not f.empty]

    if not frames:
        raise RuntimeError("No CSVs loaded -- check BASE_DIR, MODELS and TEST_JSON")

    per_chain = pd.concat(frames, ignore_index=True)
    per_chain.to_csv(OUT_DIR / "per_chain_metrics.csv", index=False)

    agg = (per_chain
           .groupby(["model", "split"], sort=False)
           .agg(n_chains=("Sequence_ID", "count"),
                **{
                    f"{RECOVERY_COL}_mean": (RECOVERY_COL, "mean"),
                    f"{RECOVERY_COL}_sem": (RECOVERY_COL, "sem"),
                    f"{RECOVERY_COL}_median": (RECOVERY_COL, "median"),
                    "perplexity_mean": ("perplexity", "mean"),
                    "perplexity_sem": ("perplexity", "sem"),
                    "perplexity_median": ("perplexity", "median"),
                })
           .reset_index())

    agg.to_csv(OUT_DIR / "model_summary.csv", index=False)
    plot_summary(agg, OUT_DIR / "recovery_and_perplexity.png")

    # Models must be compared on the same chains; unequal counts mean one
    # run is missing structures the others have.
    counts = agg.groupby("split")["n_chains"].nunique()
    if (counts > 1).any():
        print("\n[warn] models do not cover the same chains -- "
              "counts differ within a split:")
        print(agg[["model", "split", "n_chains"]].to_string(index=False))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 40)
    print("\n" + "=" * 82)
    print(agg[["model", "split", "n_chains",
               f"{RECOVERY_COL}_mean", f"{RECOVERY_COL}_sem",
               "perplexity_mean", "perplexity_sem"]].round(4).to_string(index=False))
    print(f"\nSummary   -> {OUT_DIR / 'model_summary.csv'}")
    print(f"Per-chain -> {OUT_DIR / 'per_chain_metrics.csv'}")


if __name__ == "__main__":
    main()