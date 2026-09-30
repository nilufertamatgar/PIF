#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

# ============================================================
# USER SETTINGS
# ============================================================

experiments = [
    {
        "name":          "one_to_many",
        "max_train_mut": 1,
        "csv_path":      "/dapustor/nilufer/ProteinMPNN/Amylase/csvs/one_to_many.csv",
    },
    {
        "name":          "two_to_many",
        "max_train_mut": 2,
        "csv_path":      "/dapustor/nilufer/ProteinMPNN/Amylase/csvs/base_two_to_many.csv",
    },
    {
        "name":          "three_to_many",
        "max_train_mut": 3,
        "csv_path":      "/dapustor/nilufer/ProteinMPNN/Amylase/csvs/Three_to_many.csv",
    },
    {
        "name":          "four_to_many",
        "max_train_mut": 4,
        "csv_path":      "/dapustor/nilufer/ProteinMPNN/Amylase/csvs/Four_to_many.csv",
    },
]

models = [
    {
        "name":                "ProteinMPNN",
        "npz_folder_template": None,
        "npz_folder_fixed":    "/dapustor/nilufer/ProteinMPNN/Amylase/Base_02/Test_Score_Inference",
    },
    {
        "name":                "PIF",
        "npz_folder_template": "/dapustor/nilufer/ProteinMPNN/New_training/Amylase_Inference_1_4/CPO_{exp_name}/Test_Score_Inference/score_only",
        "npz_folder_fixed":    None,
    },
]

K_VALUES         = [10, 20]   # SR@K values
ACTIVE_THRESHOLD = 0.155       # wild-type activity threshold
MIN_SAMPLES      = 10          # exclude mutation loads with fewer sequences

output_dir = Path("/dapustor/nilufer/ProteinMPNN/New_training/Amylase_Inference_1_4/Pearson")
output_dir.mkdir(parents=True, exist_ok=True)

# ============================================================
# LOADING
# ============================================================

def load_npz_scores(npz_folder):
    npz_folder = Path(npz_folder)
    npz_files  = sorted(npz_folder.glob("*_fasta_*.npz"))
    layout     = "flat"

    if not npz_files:
        npz_files = sorted(npz_folder.glob("*/score_only/*_fasta_*.npz"))
        layout    = "nested"

    if not npz_files:
        npz_files = sorted(npz_folder.glob("*/*_fasta_*.npz"))
        layout    = "nested_2"

    if not npz_files:
        print(f"[WARN] No NPZ files found in {npz_folder}")
        return pd.DataFrame(columns=["sequence", "mean_score"])

    print(f"  Loaded {len(npz_files)} NPZ files ({layout}) from {npz_folder.name}")

    rows = []
    for f in npz_files:
        data = np.load(f, allow_pickle=True)
        rows.append({
            "sequence":   str(data["seq_str"]).strip(),
            "mean_score": float(np.mean(data["score"])),
        })

    return pd.DataFrame(rows)


def load_csv_targets(csv_path):
    df = pd.read_csv(csv_path)
    df["sequence"]      = df["sequence"].astype(str).str.strip()
    df["target"]        = df["target"].astype(float)
    df["num_mutations"] = df["num_mutations"].astype(int)

    test_df = df[df["set"].astype(str).str.lower() == "test"].copy()
    print(f"  Test sequences: {len(test_df)} | "
          f"mut distribution: {dict(test_df['num_mutations'].value_counts().sort_index())}")
    return test_df

# ============================================================
# METRICS
# ============================================================

def compute_metrics(score_df, target_df, k_values, active_threshold, min_samples):
    """Compute Pearson, Spearman, SR@K per mutation load."""
    merged = score_df.merge(
        target_df[["sequence", "target", "num_mutations"]],
        on="sequence", how="inner",
    )

    if merged.empty:
        return {}

    # negate NLL → log-likelihood (higher=better)
    merged["log_likelihood"] = -merged["mean_score"]

    results = {}
    for mut_load in sorted(merged["num_mutations"].unique()):
        sub = merged[merged["num_mutations"] == mut_load]
        n   = len(sub)

        # skip if below minimum samples
        if n < min_samples:
            print(f"    [SKIP] test_mut={mut_load} n={n} < MIN_SAMPLES={min_samples}")
            continue

        # correlations
        if n >= 3:
            r_p, _ = pearsonr(sub["log_likelihood"], sub["target"])
            r_s, _ = spearmanr(sub["log_likelihood"], sub["target"])
        else:
            r_p = r_s = np.nan

        # SR@K — uses mean_score (NLL, lower=better) → sort ascending
        srk = {}
        for k in k_values:
            if k > n:
                srk[k] = np.nan
            else:
                top_k = sub.sort_values("mean_score", ascending=True).head(k)
                srk[k] = 100.0 * (top_k["target"] > active_threshold).sum() / k

        
        n_active = int((sub["target"] > active_threshold).sum())  # ← add

        results[mut_load] = {
            "pearson":  float(r_p),
            "spearman": float(r_s),
            "srk":      srk,
            "n":        n,
            "n_active": n_active,  # ← add
        }

    return results

def plot_combined_baseline_finetuned(
    baseline_results,
    finetuned_results,
    finetuned_name,
    test_loads,
    metric,
    k=None,
    title="",
    output_path=None,
    vmin=0.0,
    vmax=0.8,
    fmt=".2f",
    n_active_matrix=None,
):
    train_loads  = sorted(finetuned_results.keys())
    gap_fraction = 0.2  # ← reduced from 0.5

    n_data_rows = 1 + len(train_loads)
    n_cols      = len(test_loads)

    full_matrix  = np.full((n_data_rows, n_cols), np.nan)
    n_matrix     = np.full((n_data_rows, n_cols), 0, dtype=int)
    n_act_matrix = np.full((n_data_rows, n_cols), 0, dtype=int)

    # baseline row (row 0)
    for j, test_mut in enumerate(test_loads):
        if test_mut in baseline_results:
            vals = baseline_results[test_mut]
            n_matrix[0, j]     = vals["n"]
            n_act_matrix[0, j] = vals["n_active"]
            if metric == "srk":
                full_matrix[0, j] = vals["srk"].get(k, np.nan)
            else:
                full_matrix[0, j] = vals[metric]

    # finetuned rows (rows 1..N)
    for i, train_mut in enumerate(train_loads):
        row_idx = i + 1
        for j, test_mut in enumerate(test_loads):
            if test_mut in finetuned_results[train_mut]:
                vals = finetuned_results[train_mut][test_mut]
                n_matrix[row_idx, j]     = vals["n"]
                n_act_matrix[row_idx, j] = vals["n_active"]
                if metric == "srk":
                    full_matrix[row_idx, j] = vals["srk"].get(k, np.nan)
                else:
                    full_matrix[row_idx, j] = vals[metric]

    # # ---- figure ----
    # fig, ax = plt.subplots(
    #     figsize=(max(6, n_cols * 0.8), max(3, (n_data_rows + gap_fraction) * 0.7))
        #                                                                    ↑ reduce from 0.9 to 0.7
    # )
    fig, ax = plt.subplots(
        figsize=(8, max(3, (n_data_rows + gap_fraction) * 0.7))  # ← change max(6, n_cols*0.8) to 8
    )

    cmap = plt.cm.Blues.copy()
    cmap.set_bad(color="#f0f0f0")

    # ---- plot baseline row ----
    im = ax.imshow(
        np.ma.masked_invalid(full_matrix[0:1, :]),
        cmap=cmap, vmin=vmin, vmax=vmax,
        aspect="auto",
        extent=[-0.5, n_cols - 0.5, -0.5, 0.5],
    )

    # ---- plot finetuned rows ----
    ax.imshow(
        np.ma.masked_invalid(full_matrix[1:, :]),
        cmap=cmap, vmin=vmin, vmax=vmax,
        aspect="auto",
        extent=[-0.5, n_cols - 0.5,
                0.5 + gap_fraction + len(train_loads),
                0.5 + gap_fraction],
    )

    # colorbar
    if metric == "srk":
        cb_label = f"$H_C$@{k} (%)"   # ← H_C
    else:
        cb_label = f"{metric.capitalize()}'s r"

    cb = plt.colorbar(im, ax=ax, label=cb_label, fraction=0.03, pad=0.02)
    cb.set_ticks([vmin, vmax/4, vmax/2, 3*vmax/4, vmax])
    cb.ax.tick_params(labelsize=10)     # ← 9pt
    cb.set_label(cb_label, fontsize=10) # ← 10pt

    # ---- y extent ----
    y_start     = 0.5 + gap_fraction
    y_end       = y_start + len(train_loads)
    y_bottom    = y_end
    y_top       = -0.5
    total_range = y_bottom - y_top

    ax.set_ylim(y_bottom, y_top)

    # ---- grid fractions ----
    baseline_y_min  = 1 - (0.5  - y_top) / total_range
    baseline_y_max  = 1.0
    finetuned_y_min = 1 - (y_end   - y_top) / total_range
    finetuned_y_max = 1 - (y_start - y_top) / total_range

    # vertical lines — baseline
    for j in range(n_cols + 1):
        ax.axvline(j - 0.5, color="white", linewidth=1.5,
                   ymin=baseline_y_min, ymax=baseline_y_max)

    # horizontal lines — baseline
    ax.axhline(-0.5, color="white", linewidth=1.5, xmin=0, xmax=1)
    ax.axhline(0.5,  color="white", linewidth=1.5, xmin=0, xmax=1)

    # vertical lines — finetuned
    for j in range(n_cols + 1):
        ax.axvline(j - 0.5, color="white", linewidth=1.5,
                   ymin=finetuned_y_min, ymax=finetuned_y_max)

    # horizontal lines — finetuned
    for i in range(len(train_loads) + 1):
        ax.axhline(y_start + i, color="white", linewidth=1.5,
                   xmin=0, xmax=1)

    # ---- annotate baseline cells ----
    for j in range(n_cols):
        val = full_matrix[0, j]
        if np.isnan(val):
            ax.text(j, 0, "—", ha="center", va="center",
                    fontsize=11, color="lightgrey")
            continue
        bg         = (val - vmin) / (vmax - vmin)
        text_color = "white" if bg > 0.55 else "black"
        ax.text(j, 0, f"{val:{fmt}}",
                ha="center", va="center",
                fontsize=11, color=text_color, fontweight="bold")  # ← 10pt

    # ---- annotate finetuned cells ----
    for i, train_mut in enumerate(train_loads):
        y_pos = y_start + i + 0.5
        for j in range(n_cols):
            val = full_matrix[i + 1, j]
            if np.isnan(val):
                ax.text(j, y_pos, "—", ha="center", va="center",
                        fontsize=11, color="lightgrey")
                continue
            bg         = (val - vmin) / (vmax - vmin)
            text_color = "white" if bg > 0.55 else "black"
            ax.text(j, y_pos, f"{val:{fmt}}",
                    ha="center", va="center",
                    fontsize=11, color=text_color, fontweight="bold")  # ← 10pt

    # ---- y-axis ----
    y_tick_positions = [0] + [y_start + i + 0.5 for i in range(len(train_loads))]
    y_tick_labels    = [""] + [str(t) for t in train_loads]
    ax.set_yticks(y_tick_positions)
    ax.set_yticklabels(y_tick_labels, fontsize=10)  # ← 9pt
    ax.set_ylabel("Max mutational load of train set", fontsize=10)  # ← 10pt
    ax.yaxis.set_label_coords(-0.12, 0.40)  # ← change -0.12 to -0.08 (closer to axis)

    # ---- "Baseline" label — y-tick for row 0 ----
    ax.annotate(
        "ProteinMPNN",
        xy=(0, 0),
        xycoords=("axes fraction", "data"),
        xytext=(-5, 8),
        textcoords="offset points",
        ha="right", va="bottom",
        fontsize=12,              # ← 10pt
        fontstyle="italic",
        fontweight="bold",
        annotation_clip=False,
    )

    # ---- "PIF" label — just above row 1 (first finetuned row) ----
    finetuned_row1_y = y_start + 0.5  # center of first finetuned row
    ax.annotate(
        finetuned_name,
        xy=(0, finetuned_row1_y),
        xycoords=("axes fraction", "data"),
        xytext=(-5, 8),           # ← just above row 1
        textcoords="offset points",
        ha="right", va="bottom",
        fontsize=12,              # ← 10pt
        fontstyle="italic",
        fontweight="bold",
        annotation_clip=False,
    )

    # ---- x-axis ----
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(test_loads, fontsize=10)  # ← 9pt
    ax.set_xlabel("Mutational load of test set", fontsize=10)  # ← 10pt

    # ---- top x-axis n= and act= ----
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(range(n_cols))
    ax2.set_xticklabels(
        [f"n={n_matrix[1:, j].max()}\nact={n_act_matrix[1:, j].max()}"
         for j in range(n_cols)],
        fontsize=10,  # ← 8pt
    )

    # ---- title centred over axes ----
    plt.tight_layout()
    plt.subplots_adjust(left=0.22)

    ax_pos   = ax.get_position()
    center_x = (ax_pos.x0 + ax_pos.x1) / 2

    # SR → H_C in title
    if metric == "srk":
        display_title = title.replace(f"SR@{k}", f"$H_C$@{k}")
    else:
        display_title = title

    # fig.suptitle(
    #     display_title,
    #     fontsize=10,
    #     y=1.03,        # ← increase from 1.00 to 1.03
    #     x=center_x,
    #     ha="center",
    # )

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {output_path}")
    else:
        plt.show()

# ============================================================
# MAIN COMPUTATION
# ============================================================

all_results = {}

for model in models:
    model_name = model["name"]
    all_results[model_name] = {}

    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")

    for exp in experiments:
        exp_name  = exp["name"]
        max_train = exp["max_train_mut"]
        csv_path  = exp["csv_path"]

        if model["npz_folder_template"] is not None:
            npz_folder = model["npz_folder_template"].format(exp_name=exp_name)
        else:
            npz_folder = model["npz_folder_fixed"]

        print(f"\n  [{exp_name}] max_train_mut={max_train}")

        score_df = load_npz_scores(npz_folder)
        if score_df.empty:
            continue

        target_df = load_csv_targets(csv_path)

        metrics = compute_metrics(
            score_df, target_df,
            k_values=K_VALUES,
            active_threshold=ACTIVE_THRESHOLD,
            min_samples=MIN_SAMPLES,
        )

        all_results[model_name][max_train] = metrics
        for mut, vals in sorted(metrics.items()):
            print(f"    test_mut={mut} | n={vals['n']} | "
                  f"pearson={vals['pearson']:.4f} | "
                  f"spearman={vals['spearman']:.4f} | "
                  f"SR@K={vals['srk']}")

# ============================================================
# GET COMMON TEST/TRAIN LOADS
# ============================================================

all_test_loads = sorted(set(
    mut
    for results in all_results.values()
    for d in results.values()
    for mut in d.keys()
))

all_train_loads = sorted(set(
    train_mut
    for results in all_results.values()
    for train_mut in results.keys()
))

# ============================================================
# IDENTIFY BASELINE AND FINETUNED MODEL
# ============================================================

baseline_name  = next(m["name"] for m in models if m["npz_folder_template"] is None)
finetuned_name = next(m["name"] for m in models if m["npz_folder_template"] is not None)

baseline_res   = all_results[baseline_name]
finetuned_res  = all_results[finetuned_name]

# baseline has same values for all train_muts — use first train_mut as representative
first_train_mut  = sorted(baseline_res.keys())[0]
baseline_by_test = baseline_res[first_train_mut]  # {test_mut: {pearson, spearman, srk, n}}

# n_active per test mutation — from finetuned first train_mut
first_finetuned_train = sorted(finetuned_res.keys())[0]
n_active_per_test = [
    finetuned_res[first_finetuned_train][test_mut]["n_active"]
    if test_mut in finetuned_res[first_finetuned_train] else 0
    for test_mut in all_test_loads
]

# ============================================================
# COMBINED BASELINE + FINETUNED PLOTS
# ============================================================

# ---- Pearson ----
plot_combined_baseline_finetuned(
    baseline_results=baseline_by_test,
    finetuned_results=finetuned_res,
    finetuned_name=finetuned_name,
    test_loads=all_test_loads,
    metric="pearson",
    title=f"Pearson's r — {baseline_name} vs {finetuned_name}",
    output_path=output_dir / "pearson_combined.png",
    vmin=0.0, vmax=0.8, fmt=".2f",
)

# ---- Spearman ----
plot_combined_baseline_finetuned(
    baseline_results=baseline_by_test,
    finetuned_results=finetuned_res,
    finetuned_name=finetuned_name,
    test_loads=all_test_loads,
    metric="spearman",
    title=f"Spearman's r — {baseline_name} vs {finetuned_name}",
    output_path=output_dir / "spearman_combined.png",
    vmin=0.0, vmax=0.8, fmt=".2f",
)

# ---- SR@K ----
for k in K_VALUES:
    plot_combined_baseline_finetuned(
        baseline_results=baseline_by_test,
        finetuned_results=finetuned_res,
        finetuned_name=finetuned_name,
        test_loads=all_test_loads,
        metric="srk",
        k=k,
        title=f"SR@{k} — {baseline_name} vs {finetuned_name}",
        output_path=output_dir / f"srk{k}_combined.png",
        vmin=0.0, vmax=50.0, fmt=".1f",
        n_active_matrix=n_active_per_test,
    )

# ============================================================
# SAVE SUMMARY CSV
# ============================================================

summary_rows = []
for model_name, results in all_results.items():
    for train_mut, metrics in results.items():
        for test_mut, vals in metrics.items():
            row = {
                "model":         model_name,
                "max_train_mut": train_mut,
                "test_mut":      test_mut,
                "pearson":       vals["pearson"],
                "spearman":      vals["spearman"],
                "n":             vals["n"],
                "n_active":      vals["n_active"],
            }
            for k in K_VALUES:
                row[f"SR@{k}"] = vals["srk"][k]
            summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_csv = output_dir / "summary.csv"
summary_df.to_csv(summary_csv, index=False)
print(f"\nSaved summary: {summary_csv}")
print(summary_df.to_string(index=False))