#!/usr/bin/env python3
"""
03_pbr_sensitivity_sweep.py

Sweep the bin-count parameter to test the stability of the PBR estimate.

For each MRI modality and each bin count in {6, 8, 10, 12}, recompute:
  - Ambiguous bins (minority fraction > 0.10, n >= min_bin_n)
  - Weighted PBR across ambiguous bins

This produces the 4 x 4 PBR sensitivity matrix reported in the paper:
  mean = 0.332, SD = 0.014, CV = 4.3%, range = [0.299, 0.353]
and visualized in Supplementary Figure S1.

Ewing MA. Pre-Deployment Diagnostics for AI-Assisted Prognostic Prediction
Using the Yale Brain Metastases Longitudinal Data. NEJM AI (submitted).

Usage:
    python 03_pbr_sensitivity_sweep.py \\
        --transitions-dir ./paper1_outputs \\
        --output-dir ./paper1_outputs
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


MODALITIES = ["FLAIR", "POST", "T2", "PRE"]
MODALITY_DISPLAY = {
    "FLAIR": "FLAIR",
    "POST": "T1 Post",
    "T2": "T2",
    "PRE": "T1 Pre",
}
BIN_COUNTS = [6, 8, 10, 12]


def compute_pbr(transitions, n_bins, min_bin_n=5, ambig_thr=0.10):
    """Compute weighted PBR for a given bin count."""
    try:
        bin_col = pd.qcut(
            transitions["lesion_proxy"], q=n_bins,
            labels=False, duplicates="drop",
        ).astype(str)
    except ValueError:
        # fallback for thin data
        unique_vals = transitions["lesion_proxy"].nunique()
        use_bins = max(2, min(n_bins, unique_vals))
        bin_col = pd.qcut(
            transitions["lesion_proxy"], q=use_bins,
            labels=False, duplicates="drop",
        ).astype(str)

    df = transitions.copy()
    df["state_bin"] = bin_col

    rows = []
    for b, bg in df.groupby("state_bin"):
        n_prog = int((bg["y_class"] == 1).sum())
        n_resp = int((bg["y_class"] == 0).sum())
        total = int(len(bg))
        minority = min(n_prog, n_resp)
        rows.append({
            "state_bin": b,
            "n": total,
            "minority_frac": minority / total if total else np.nan,
            "ambiguous": (minority / total >= ambig_thr) if total else False,
        })
    bin_stats = pd.DataFrame(rows)
    ambig = bin_stats[bin_stats["ambiguous"] & (bin_stats["n"] >= min_bin_n)]
    if len(ambig) == 0:
        return np.nan, 0, len(bin_stats)
    pbr = float(np.average(ambig["minority_frac"], weights=ambig["n"]))
    return pbr, int(len(ambig)), int(len(bin_stats))


def run(transitions_dir, output_dir):
    rows = []
    for mod in MODALITIES:
        path = transitions_dir / f"paper1_transitions_{mod.lower()}.csv"
        if not path.exists():
            print(f"WARNING: {path} not found, skipping {mod}", file=sys.stderr)
            continue
        trans = pd.read_csv(path)
        for n_bins in BIN_COUNTS:
            pbr, n_ambig, n_total = compute_pbr(trans, n_bins)
            rows.append({
                "modality": mod,
                "n_bins": n_bins,
                "PBR_weighted": pbr,
                "n_ambiguous_bins": n_ambig,
                "n_total_bins": n_total,
            })
            print(f"  {mod:6s}  {n_bins:2d} bins  PBR={pbr:.4f}  "
                  f"ambig={n_ambig}/{n_total}")

    sweep = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(output_dir / "paper1_pbr_sensitivity_sweep.csv", index=False)

    # Pivot to modality x bins matrix
    mat = sweep.pivot(index="modality", columns="n_bins", values="PBR_weighted")
    mat = mat.reindex(MODALITIES)
    mat.index = [MODALITY_DISPLAY[m] for m in mat.index]
    mat.to_csv(output_dir / "paper1_pbr_sensitivity_matrix.csv")

    # Stats
    vals = sweep["PBR_weighted"].dropna().values
    stats = pd.DataFrame([{
        "mean": vals.mean(),
        "std": vals.std(),
        "cv_percent": vals.std() / vals.mean() * 100,
        "min": vals.min(),
        "max": vals.max(),
        "n_configurations": len(vals),
    }])
    stats.to_csv(output_dir / "paper1_pbr_sensitivity_stats.csv", index=False)

    print(f"\n=== PBR sensitivity summary ===")
    print(stats.to_string(index=False))

    # Plot Figure S1 heatmap
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    im = ax.imshow(mat.values, cmap="YlOrRd", vmin=0.28, vmax=0.38, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            color = "white" if val > 0.33 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    color=color, fontsize=11, fontweight="bold")
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels([f"{c} bins" for c in mat.columns])
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index)
    ax.set_xlabel("Bin count")
    ax.set_ylabel("MRI sequence")
    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cbar.set_label("Weighted PBR")
    summary = (f"Mean = {vals.mean():.3f}   SD = {vals.std():.3f}   "
               f"CV = {vals.std()/vals.mean()*100:.1f}%   "
               f"Range = [{vals.min():.3f}, {vals.max():.3f}]")
    fig.text(0.5, -0.02, summary, ha="center", fontsize=10, style="italic")
    plt.tight_layout()
    plt.savefig(output_dir / "Figure_S1_PBR_sensitivity.png",
                dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\nSaved: {output_dir / 'Figure_S1_PBR_sensitivity.png'}")


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--transitions-dir", type=Path, required=True,
                    help="Directory containing paper1_transitions_<modality>.csv")
    ap.add_argument("--output-dir", type=Path, default=Path("./paper1_outputs"))
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.transitions_dir.is_dir():
        print(f"ERROR: transitions directory not found: {args.transitions_dir}",
              file=sys.stderr)
        sys.exit(1)
    run(args.transitions_dir, args.output_dir)


if __name__ == "__main__":
    main()
