#!/usr/bin/env python3
"""
Parse an AuxDPO training log and plot delta-related diagnostics.

Plots:
  1. delta distribution over epochs  (mean, std band, min/max band)
  2. delta frac_nonzero over epochs  (collapse check)
  3. delta per-step magnitude (mean_abs, max_abs) and change
"""

import re
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")            # headless-safe
import matplotlib.pyplot as plt


def _f(x):
    return float(x)


def parse_log(log_path):
    step_rows = []    # from "delta stats" lines (per step)
    epoch_rows = []   # from "AuxDPO delta (epoch N)" lines (per epoch)

    step_re = re.compile(
        r"delta stats.*?epoch=(\d+)\s*\|\s*step=(\d+)/(\d+)\s*\|\s*"
        r"global_step=(\d+)\s*\|\s*mean_abs=([\deE.+-]+)\s*\|\s*"
        r"max_abs=([\deE.+-]+)\s*\|\s*change=([\deE.+-]+)"
    )
    epoch_re = re.compile(
        r"AuxDPO delta \(epoch (\d+)\)\s*\|\s*mean=([\deE.+-]+)\s*\|\s*"
        r"std=([\deE.+-]+)\s*\|\s*min=([\deE.+-]+)\s*\|\s*"
        r"max=([\deE.+-]+)\s*\|\s*frac_nonzero=([\deE.+-]+)"
    )

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = step_re.search(line)
            if m:
                step_rows.append({
                    "epoch": int(m.group(1)),
                    "step": int(m.group(2)),
                    "global_step": int(m.group(4)),
                    "mean_abs": _f(m.group(5)),
                    "max_abs": _f(m.group(6)),
                    "change": _f(m.group(7)),
                })
                continue
            m = epoch_re.search(line)
            if m:
                epoch_rows.append({
                    "epoch": int(m.group(1)),
                    "mean": _f(m.group(2)),
                    "std": _f(m.group(3)),
                    "min": _f(m.group(4)),
                    "max": _f(m.group(5)),
                    "frac_nonzero": _f(m.group(6)),
                })
    return step_rows, epoch_rows


def plot_distribution(epoch_rows, out_path):
    ep   = [r["epoch"] for r in epoch_rows]
    mean = [r["mean"] for r in epoch_rows]
    std  = [r["std"] for r in epoch_rows]
    mn   = [r["min"] for r in epoch_rows]
    mx   = [r["max"] for r in epoch_rows]

    plt.figure(figsize=(10, 6))
    # min/max band (full range of delta values)
    plt.fill_between(ep, mn, mx, alpha=0.15, color="tab:blue", label="min–max range")
    # mean ± std band
    lower = [m - s for m, s in zip(mean, std)]
    upper = [m + s for m, s in zip(mean, std)]
    plt.fill_between(ep, lower, upper, alpha=0.35, color="tab:blue", label="mean ± std")
    # mean line
    plt.plot(ep, mean, color="tab:blue", lw=2, label="mean")
    plt.axhline(0.0, color="gray", ls="--", lw=1)

    plt.xlabel("epoch")
    plt.ylabel("delta value")
    plt.title("Delta distribution over epochs")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def plot_frac_nonzero(epoch_rows, out_path):
    ep = [r["epoch"] for r in epoch_rows]
    fn = [r["frac_nonzero"] for r in epoch_rows]

    plt.figure(figsize=(10, 5))
    plt.plot(ep, fn, color="tab:green", lw=2, marker="o", ms=3)
    plt.ylim(0, 1.02)
    plt.axhline(1.0, color="gray", ls="--", lw=1, label="all delta active")
    plt.xlabel("epoch")
    plt.ylabel("fraction of delta nonzero")
    plt.title("Delta frac_nonzero over epochs (collapse check)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def plot_step_dynamics(step_rows, out_path):
    gs       = [r["global_step"] for r in step_rows]
    mean_abs = [r["mean_abs"] for r in step_rows]
    max_abs  = [r["max_abs"] for r in step_rows]
    change   = [r["change"] for r in step_rows]

    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax[0].plot(gs, mean_abs, color="tab:blue", lw=1, label="mean_abs")
    ax[0].plot(gs, max_abs, color="tab:red", lw=1, alpha=0.7, label="max_abs")
    ax[0].set_ylabel("|delta| magnitude")
    ax[0].set_title("Delta magnitude per step")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(gs, change, color="tab:purple", lw=1)
    ax[1].set_ylabel("delta change / step")
    ax[1].set_xlabel("global step")
    ax[1].set_title("Delta per-step change")
    ax[1].set_yscale("log")   # change spans orders of magnitude; log helps
    ax[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log_file")
    ap.add_argument("--out_dir", default="./delta_plots")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    step_rows, epoch_rows = parse_log(args.log_file)
    print(f"Parsed {len(step_rows)} step rows, {len(epoch_rows)} epoch rows")

    if epoch_rows:
        plot_distribution(epoch_rows, out / "delta_distribution.png")
        plot_frac_nonzero(epoch_rows, out / "delta_frac_nonzero.png")
    if step_rows:
        plot_step_dynamics(step_rows, out / "delta_step_dynamics.png")


if __name__ == "__main__":
    main()