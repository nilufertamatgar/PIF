#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS
# ============================================================
BASE_DIR = "/home/proif/nilufer/ESM_IF/NuCB"

EXPERIMENT = "cases"
SPLIT = "test"
CHAIN = "A"
SCORE_FILENAME = "5OMT_A_scores.csv"

POSITIVE_TARGETS = {1,2,3}        # {3} or {2,3} etc.

# How many top-ranked sequences to call positive.
#   None -> K = n_pos (budget-matched: precision == recall == F1)
#   int  -> fixed cutoff, e.g. a realistic screening budget
K_VALUES = [10, 100,176,9222]

models = [
    {"name": "Baseline",              "dir": f"{BASE_DIR}/Baseline/{SPLIT}/chain_{CHAIN}"},
    # {"name": "FiLM_Act_neg_pos_th_1", "dir": f"{BASE_DIR}/FiLM_Act_neg_5e-7_pos_th_1/{SPLIT}/chain_{CHAIN}"},
    # {"name": "FiLM_Act_neg_pos_th_2", "dir": f"{BASE_DIR}/FiLM_Act_neg_5e-7_pos_th_2/{SPLIT}/chain_{CHAIN}"},
    # {"name": "FiLM_Act_neg_1e-6_pos_th_2","dir": f"{BASE_DIR}/FiLM_Act_neg_1e-6_pos_th_2/{SPLIT}/chain_{CHAIN}"},
    # {"name": "FiLM_WT_neg_1e-6_pos_th_2", "dir": f"{BASE_DIR}/FiLM_WT_neg_1e-6_pos_th_2/{SPLIT}/chain_{CHAIN}"},
    # {"name": "FiLM_Act_neg_1e-6_pos_th_2_12", "dir": f"{BASE_DIR}/FiLM_Act_neg_5e-7_pos_th_2_12/{SPLIT}/chain_{CHAIN}"},
    # {"name": "SPPO", "dir": f"{BASE_DIR}/SPPO_1e-6/{SPLIT}/chain_{CHAIN}"},
    # {"name": "FPA", "dir": f"{BASE_DIR}/FPA/{SPLIT}/chain_{CHAIN}"},
    # {"name": "FPA_no_co", "dir": f"{BASE_DIR}/FPA_no_co/{SPLIT}/chain_{CHAIN}"},

    # {"name": "FPA_no_film", "dir": f"{BASE_DIR}/FPA_no_film/{SPLIT}/chain_{CHAIN}"},
    {"name": "CPO","dir": f"{BASE_DIR}/CPO_new/{SPLIT}/chain_{CHAIN}"},
    {"name": "Case_1_lm_1","dir": f"{BASE_DIR}/Case_1_lm_1/{SPLIT}/chain_{CHAIN}"},
    {"name": "Case_1_lm_01","dir": f"{BASE_DIR}/Case_1_lm_01/{SPLIT}/chain_{CHAIN}"},
    {"name": "Case_2_lm_1","dir": f"{BASE_DIR}/Case_2_lm_1/{SPLIT}/chain_{CHAIN}"},
    {"name": "Case_2_lm_01","dir": f"{BASE_DIR}/Case_2_lm_01/{SPLIT}/chain_{CHAIN}"},
    {"name": "Case_3_lm_1","dir": f"{BASE_DIR}/Case_3_lm_1/{SPLIT}/chain_{CHAIN}"},
    {"name": "Case_3_lm_01","dir": f"{BASE_DIR}/Case_3_lm_01/{SPLIT}/chain_{CHAIN}"},


    

   
   
    
]

POS_LABEL = "+".join(str(t) for t in sorted(POSITIVE_TARGETS))
POS_TAG = "_".join(str(t) for t in sorted(POSITIVE_TARGETS))

output_dir = Path(f"{BASE_DIR}/prf1/{EXPERIMENT}/{SPLIT}")
output_csv = output_dir / f"confusion_counts_target{POS_TAG}.csv"


def k_label(k):
    return "n_pos" if k is None else str(k)


# ============================================================
# LOADING
# ============================================================
def parse_seqid(seqid):
    """'test_12988_target_0' -> ('test_12988', 0.0)"""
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
# CONFUSION MATRIX
# ============================================================
def confusion_at_k(merged, k=None):
    """Predict the K HIGHEST log-likelihood sequences as positive.

    ESM-IF log_likelihood is higher = better, the opposite of ProteinMPNN's NLL.
    k=None uses K = n_pos, where FP == FN so precision == recall == F1.
    """
    n = len(merged)
    n_pos = int(merged["is_positive"].sum())
    if n_pos == 0:
        return None

    k_eff = n_pos if k is None else int(k)
    if k_eff > n:
        return None

    ranked = merged.sort_values("log_likelihood", ascending=False, kind="mergesort")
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

    # Load every model once, then evaluate at each K.
    loaded = []
    first = True

    for m in models:
        name = m["name"]
        mdf = load_model_scores(m)
        if mdf.empty:
            print(f"[{name}] no rows, skipping")
            continue

        mdf["is_positive"] = (
            mdf["target"].astype(int).isin(POSITIVE_TARGETS).astype(int)
        )

        if first:
            print(f"\nSplit '{SPLIT}': {len(mdf)} sequences")
            print(mdf["target"].astype(int).value_counts().sort_index().to_string())
            print(f"\nPositive class: target in {{{POS_LABEL}}} "
                  f"-> n_pos = {int(mdf['is_positive'].sum())}")
            first = False

        # Sanity: log-likelihood should INCREASE with target
        print(f"[{name}] mean log_likelihood by target: "
              + str(mdf.groupby(mdf['target'].astype(int))['log_likelihood']
                       .mean().round(4).to_dict()))

        loaded.append((name, mdf))

    if not loaded:
        raise RuntimeError("No models loaded")

    rows = []

    for k in K_VALUES:
        results = []

        for name, mdf in loaded:
            cm = confusion_at_k(mdf, k=k)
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