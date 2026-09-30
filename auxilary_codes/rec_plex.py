#!/usr/bin/env python3
"""
Summarise ProteinMPNN sampling runs across models and Single/Multi splits.



Reported per (model, split):
  seq_recovery        mean over sampled sequences
  perplexity          mean over PDBs of exp(native score)          [designed part]
  global_perplexity   mean over PDBs of exp(native global_score)   [whole complex]
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS
# ============================================================
BASE_DIR = "/dapustor/nilufer/ProteinMPNN/Sampled_Sequences"

models = [
    {"name": "base_02", "dir": f"{BASE_DIR}/base_02"},
    {"name": "Amylase_FiLM_WT_neg", "dir":f"{BASE_DIR}/Amylase_FiLM_WT_neg"},
    {"name": "IRED_FiLM", "dir":f"{BASE_DIR}/IRED_FiLM"},
    {"name": "Trbp_FiLM_Act_neg", "dir":f"{BASE_DIR}/Trbp_FiLM_Act_neg"},
    {"name": "Nucb_FiLM_Act_neg_sampling_2", "dir":f"{BASE_DIR}/Nucb_FiLM_Act_neg_sampling_2"},
    {"name": "Nucb_Case_3_lm_1_last", "dir":f"{BASE_DIR}/Nucb_Case_3_lm_1_last"},

    # {"name": "Act_sft",  "dir": f"{BASE_DIR}/Act_sft"},
    # add finetuned models here
]

SPLITS = ["Single", "Multi"]

output_dir = Path(f"{BASE_DIR}/summary")
output_csv = output_dir / "model_summary.csv"
output_per_pdb_csv = output_dir / "per_pdb_metrics.csv"
output_png = output_dir / "recovery_and_perplexity.png"


# ============================================================
# PARSING
# ============================================================
def parse_header(header):
    """Pull key=value pairs out of a FASTA header line."""
    out = {}
    for m in re.finditer(r"(\w+)\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", header):
        out[m.group(1)] = float(m.group(2))
    return out


def parse_fa(path):
    """Return (native_dict, [sampled_dicts]) from one ProteinMPNN .fa file."""
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                records.append(parse_header(line[1:]))

    if not records:
        return None, []

    # The native record has no seq_recovery; sampled records do.
    native = records[0]
    sampled = [r for r in records[1:] if "seq_recovery" in r]
    return native, sampled


def collect(model, split):
    seq_dir = Path(model["dir"]) / split / "seqs"
    fa_files = sorted(seq_dir.glob("*.fa"))

    if not fa_files:
        print(f"[warn] [{model['name']}/{split}] no .fa files under {seq_dir}")
        return pd.DataFrame()

    rows = []
    n_no_native = n_no_sampled = 0

    for fa in fa_files:
        native, sampled = parse_fa(fa)

        if native is None or "global_score" not in native:
            n_no_native += 1
            continue
        if not sampled:
            n_no_sampled += 1

        rows.append({
            "model": model["name"],
            "split": split,
            "pdb": fa.stem,
            "native_score": native.get("score", np.nan),
            "native_global_score": native["global_score"],
            "perplexity": float(np.exp(native.get("score", np.nan))),
            "global_perplexity": float(np.exp(native["global_score"])),
            "n_sampled": len(sampled),
            "seq_recovery": float(np.mean([s["seq_recovery"] for s in sampled]))
                            if sampled else np.nan,
        })

    msg = f"[{model['name']}/{split}] {len(rows)} PDBs from {len(fa_files)} files"
    if n_no_native:
        msg += f" | {n_no_native} without a parseable native record"
    if n_no_sampled:
        msg += f" | {n_no_sampled} without sampled sequences"
    print(msg)

    return pd.DataFrame(rows)


# ============================================================
# PLOT
# ============================================================
def plot_summary(summary, out_path):
    names = [m["name"] for m in models if (summary["model"] == m["name"]).any()]
    if not names:
        print("Nothing to plot")
        return

    x = np.arange(len(names))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(max(14, 4.5 * len(names)), 5.5))

    panels = [
        ("seq_recovery",      "Sequence recovery",              axes[0]),
        ("perplexity",        "Perplexity (designed part)",     axes[1]),
        ("global_perplexity", "Perplexity (whole complex)",     axes[2]),
    ]

    for col, title, ax in panels:
        for i, split in enumerate(SPLITS):
            vals, errs = [], []
            for nm in names:
                row = summary[(summary["model"] == nm) & (summary["split"] == split)]
                if row.empty:
                    vals.append(np.nan); errs.append(0.0)
                else:
                    vals.append(row.iloc[0][col])
                    errs.append(row.iloc[0][f"{col}_sem"])

            pos = x + (i - (len(SPLITS) - 1) / 2) * width
            bars = ax.bar(pos, vals, width, yerr=errs, capsize=3, label=split)

            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                            f"{v:.3f}", ha="center", va="bottom", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Split", fontsize=8)

    axes[0].set_ylabel("Recovery")
    axes[1].set_ylabel("Perplexity")

    fig.suptitle("ProteinMPNN sampling: recovery and native-sequence perplexity",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


# ============================================================
# MAIN
# ============================================================
def main():
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = [collect(m, s) for m in models for s in SPLITS]
    frames = [f for f in frames if not f.empty]

    if not frames:
        raise RuntimeError("No data collected — check BASE_DIR and model paths")

    per_pdb = pd.concat(frames, ignore_index=True)
    per_pdb.to_csv(output_per_pdb_csv, index=False)

    # Aggregate: mean over PDBs, plus SEM for error bars
    agg = (per_pdb
           .groupby(["model", "split"], sort=False)
           .agg(n_pdbs=("pdb", "count"),
                n_sampled=("n_sampled", "sum"),
                seq_recovery=("seq_recovery", "mean"),
                seq_recovery_sem=("seq_recovery", "sem"),
                perplexity=("perplexity", "mean"),
                perplexity_sem=("perplexity", "sem"),
                global_perplexity=("global_perplexity", "mean"),
                global_perplexity_sem=("global_perplexity", "sem"),
                native_score=("native_score", "mean"),
                native_global_score=("native_global_score", "mean"))
           .reset_index())

    agg.to_csv(output_csv, index=False)

    plot_summary(agg, output_png)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print("\n" + "=" * 90)
    print(agg[["model", "split", "n_pdbs", "seq_recovery",
               "perplexity", "global_perplexity"]].to_string(index=False))
    print(f"\nSummary   -> {output_csv}")
    print(f"Per-PDB   -> {output_per_pdb_csv}")


if __name__ == "__main__":
    main()