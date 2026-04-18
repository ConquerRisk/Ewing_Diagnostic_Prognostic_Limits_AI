#!/usr/bin/env python3
"""
01_pipeline_lesion_proxy_and_bins.py

Main analysis pipeline for the Yale Brain Metastases Longitudinal Data.

For each MRI modality (FLAIR, T1 post-contrast, T2, T1 pre-contrast):
  1. Index all scans and parse acquisition datetimes from filenames
  2. Extract a scalar lesion-burden proxy from each NIfTI volume
  3. Build consecutive-scan transition pairs within a 180-day gap
  4. Apply a deadzone filter to remove near-zero Delta-y noise
  5. Group transitions into 8 equipopulated state bins
  6. Identify ambiguous bins (minority branch fraction > 10%)
  7. Compute weighted PBR (Prognostic Blindness Risk)
  8. Fit a patient-level-split state-only logistic regression
  9. Compute PIM (Prognosis Indeterminacy Measure) and majority baseline gap
 10. Save all outputs (summary, bin stats, ambiguous bins, transitions, test predictions) to CSV

Ewing MA. Pre-Deployment Diagnostics for AI-Assisted Prognostic Prediction
Using the Yale Brain Metastases Longitudinal Data. NEJM AI (submitted).

Data source: Yale Brain Metastases Longitudinal Dataset, The Cancer Imaging
Archive (TCIA).

Usage:
    python 01_pipeline_lesion_proxy_and_bins.py \\
        --data-dir "/path/to/Yale-Brain-Mets-Longitudinal" \\
        --modality FLAIR \\
        --output-dir ./paper1_outputs

To run all four modalities, invoke the script once per modality.
"""

import argparse
import gc
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score


# ============================================================
# DEFAULT PARAMETERS (match the paper)
# ============================================================
DEFAULTS = dict(
    min_scans_per_patient=2,
    max_gap_days=180,
    downsample=2,
    robust_z_thr=3.0,
    min_component_size=20,
    delta_deadzone_q=0.20,
    n_bins=8,
    min_bin_n=5,
    ambig_thr=0.10,
    test_size=0.30,
    random_state=42,
)


# ============================================================
# LESION PROXY
# ============================================================
def refined_lesion_proxy(
    filepath,
    zthr=DEFAULTS["robust_z_thr"],
    min_comp=DEFAULTS["min_component_size"],
    ds=DEFAULTS["downsample"],
):
    """
    Scalar lesion-burden proxy derived from a 3D MRI volume.

    Pipeline:
      1. Load NIfTI volume, zero out NaN/inf
      2. Downsample by factor ds in each dimension
      3. Gaussian smooth (sigma = 0.5)
      4. Rough brain mask (positive voxels above 10th percentile)
      5. Robust z-score: (data - median) / (1.4826 * MAD)
      6. Threshold at z > zthr, label connected components
      7. Keep components of size >= min_comp
      8. Return n_bright * voxel_volume * mean_intensity
      9. Fallback cascade if primary threshold yields no components

    The proxy is an ordinal summary for grouping patients into similar
    observed states. It is NOT a clinical measurement and should not be
    interpreted as a validated lesion-volume estimate.
    """
    img = nib.load(filepath)
    data = img.get_fdata()
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    if data.ndim != 3:
        return np.nan

    if ds > 1:
        data = data[::ds, ::ds, ::ds]

    data = ndimage.gaussian_filter(data, sigma=0.5)

    positive = data > 0
    if not np.any(positive):
        return np.nan

    brain = data[positive]
    median_val = np.median(brain)
    mad = np.median(np.abs(brain - median_val))

    if mad < 1e-10:
        std_val = np.std(brain)
        if std_val < 1e-10:
            return np.nan
        z = (data - median_val) / std_val
    else:
        z = (data - median_val) / (1.4826 * mad)

    voxel_sizes = img.header.get_zooms()[:3]
    if ds > 1:
        voxel_sizes = tuple(v * ds for v in voxel_sizes)
    voxel_vol = float(np.prod(voxel_sizes))

    # Primary + two fallback thresholds for robust extraction
    for thr in [zthr, zthr * 0.66, zthr * 0.5]:
        bright = z > thr
        labeled, n_comp = ndimage.label(bright)
        if n_comp == 0:
            continue
        min_sz = min_comp if thr == zthr else max(5, min_comp // 4)
        valid_mask = np.zeros_like(bright, dtype=bool)
        for i in range(1, n_comp + 1):
            if ndimage.sum(bright, labeled, i) >= min_sz:
                valid_mask |= (labeled == i)
        if np.any(valid_mask):
            n_bright = int(np.sum(valid_mask))
            mean_intensity = float(np.mean(z[valid_mask]))
            if np.isfinite(mean_intensity) and mean_intensity > 0:
                return n_bright * voxel_vol * mean_intensity

    # Final fallback: top 2% intensity within positive brain voxels
    p98 = np.percentile(brain, 98)
    top_mask = data >= p98
    if np.any(top_mask):
        n_top = int(np.sum(top_mask))
        mean_top = float(np.mean(data[top_mask]))
        if np.isfinite(mean_top) and mean_top > 0:
            return n_top * voxel_vol * mean_top / (median_val + 1e-10)

    return np.nan


# ============================================================
# SCAN INDEXING
# ============================================================
def index_scans(base_dir, modality):
    """
    Walk the Yale directory tree and return a DataFrame with columns:
      patient_id, sequence, scan_datetime, filepath
    restricted to scans of the requested modality.
    """
    rows = []
    for f in base_dir.rglob(f"*_{modality}.nii.gz"):
        fname = f.name
        # Patient folder is two levels above each NIfTI
        patient_id = f.parent.parent.name

        dt_match = re.search(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})", fname)
        if dt_match:
            dt = pd.to_datetime(
                dt_match.group(1) + " " + dt_match.group(2).replace("-", ":"),
                errors="coerce",
            )
        else:
            dt = pd.NaT

        rows.append({
            "patient_id": patient_id,
            "sequence": modality,
            "scan_datetime": dt,
            "filepath": str(f),
        })

    return pd.DataFrame(rows).dropna(subset=["scan_datetime"]).copy()


# ============================================================
# MAIN PIPELINE
# ============================================================
def run_modality(base_dir, modality, output_dir, params):
    print(f"\n{'=' * 60}")
    print(f"  MODALITY: {modality}")
    print(f"{'=' * 60}")

    # ---- 1) index scans ----
    print("Indexing scans...")
    scan_index = index_scans(base_dir, modality)
    print(f"Total indexed {modality} scans: {len(scan_index)}")
    print(f"Patients with {modality}: {scan_index['patient_id'].nunique()}")

    # ---- 2) compute lesion proxy for each scan ----
    print("Computing lesion proxies...")
    proxies = {}
    n_exc = 0
    for _, row in tqdm(scan_index.iterrows(), total=len(scan_index), desc=modality):
        try:
            proxies[row["filepath"]] = refined_lesion_proxy(
                row["filepath"],
                zthr=params["robust_z_thr"],
                min_comp=params["min_component_size"],
                ds=params["downsample"],
            )
        except Exception:
            proxies[row["filepath"]] = np.nan
            n_exc += 1

    scan_index["lesion_proxy"] = scan_index["filepath"].map(proxies)
    before = len(scan_index)
    scan_index = scan_index.dropna(subset=["lesion_proxy"]).copy()
    after = len(scan_index)
    print(f"Proxy exceptions: {n_exc}")
    print(f"Valid proxies: {after}/{before} ({after/max(before,1):.1%})")
    print(f"Patients surviving proxy stage: {scan_index['patient_id'].nunique()}")

    # ---- 3) build transitions within patient, within 180-day gap ----
    scan_index = scan_index.sort_values(["patient_id", "scan_datetime"]).copy()
    transitions = []
    for pid, grp in scan_index.groupby("patient_id"):
        grp = grp.sort_values("scan_datetime")
        if len(grp) < params["min_scans_per_patient"]:
            continue
        vals = grp["lesion_proxy"].values
        times = grp["scan_datetime"].values
        for i in range(len(vals) - 1):
            gap = (times[i + 1] - times[i]) / np.timedelta64(1, "D")
            if gap > params["max_gap_days"] or gap <= 0:
                continue
            transitions.append({
                "patient_id": pid,
                "lesion_proxy": float(vals[i]),
                "delta_y": float(vals[i + 1] - vals[i]),
                "gap_days": float(gap),
            })

    transitions = pd.DataFrame(transitions)
    print(f"Transitions before deadzone: {len(transitions)}")

    # ---- 4) deadzone filter to remove measurement-noise Delta-y values ----
    deadzone = np.quantile(np.abs(transitions["delta_y"]), params["delta_deadzone_q"])
    transitions = transitions[np.abs(transitions["delta_y"]) > deadzone].copy()
    transitions["y_class"] = (transitions["delta_y"] > 0).astype(int)
    print(f"Transitions after deadzone (q={params['delta_deadzone_q']}): {len(transitions)}")
    print(f"Deadzone threshold |Delta-y| > {deadzone:.4f}")

    # ---- 5) state bins ----
    transitions["state_bin"] = (
        pd.qcut(transitions["lesion_proxy"], q=params["n_bins"],
                labels=False, duplicates="drop")
        .astype(str)
    )

    # ---- 6) bin statistics ----
    bin_stats = []
    for b, bg in transitions.groupby("state_bin"):
        n_prog = int((bg["y_class"] == 1).sum())
        n_resp = int((bg["y_class"] == 0).sum())
        total = int(len(bg))
        majority = max(n_prog, n_resp)
        minority = min(n_prog, n_resp)
        bin_stats.append({
            "state_bin": b,
            "n": total,
            "n_progress": n_prog,
            "n_response": n_resp,
            "majority_frac": majority / total if total else np.nan,
            "minority_frac": minority / total if total else np.nan,
            "ambiguous": (minority / total >= params["ambig_thr"]) if total else False,
        })
    bin_stats = pd.DataFrame(bin_stats).sort_values("state_bin").reset_index(drop=True)

    ambig_bins = bin_stats[
        bin_stats["ambiguous"] & (bin_stats["n"] >= params["min_bin_n"])
    ].copy()

    # ---- 7) weighted PBR ----
    if len(ambig_bins) > 0:
        PBR = np.average(ambig_bins["minority_frac"], weights=ambig_bins["n"])
    else:
        PBR = np.nan
    print(f"Ambiguous bins: {len(ambig_bins)}/{len(bin_stats)}")
    print(f"PBR (weighted): {PBR:.4f}" if np.isfinite(PBR) else "PBR: N/A")

    # ---- 8) patient-level-split logistic regression ----
    gss = GroupShuffleSplit(
        n_splits=1, test_size=params["test_size"],
        random_state=params["random_state"],
    )
    train_idx, test_idx = next(
        gss.split(transitions, groups=transitions["patient_id"])
    )
    train = transitions.iloc[train_idx].copy()
    test = transitions.iloc[test_idx].copy()

    clf = LogisticRegression(
        max_iter=1000, random_state=params["random_state"]
    )
    clf.fit(train[["lesion_proxy"]], train["y_class"])

    test["pred_class"] = clf.predict(test[["lesion_proxy"]])
    test["pred_prob_progress"] = clf.predict_proba(test[["lesion_proxy"]])[:, 1]

    overall_acc = accuracy_score(test["y_class"], test["pred_class"])
    try:
        overall_auc = roc_auc_score(test["y_class"], test["pred_prob_progress"])
    except Exception:
        overall_auc = np.nan

    # ---- 9) PIM and majority baseline in ambiguous bins ----
    test_amb = test[test["state_bin"].isin(ambig_bins["state_bin"])].copy()
    if len(test_amb) > 0:
        amb_acc = accuracy_score(test_amb["y_class"], test_amb["pred_class"])
        PIM = 1.0 - amb_acc
        test_amb = test_amb.merge(
            ambig_bins[["state_bin", "majority_frac"]],
            on="state_bin", how="left",
        )
        majority_baseline_acc = float(test_amb["majority_frac"].mean())
    else:
        amb_acc = PIM = majority_baseline_acc = np.nan

    majority_gap = amb_acc - majority_baseline_acc if np.isfinite(amb_acc) else np.nan

    # ---- 10) summary row ----
    summary = pd.DataFrame([{
        "modality": modality,
        "patients_with_scans": scan_index["patient_id"].nunique(),
        "transitions_used": len(transitions),
        "deadzone_abs_delta_threshold": deadzone,
        "n_total_bins": len(bin_stats),
        "n_ambiguous_bins": len(ambig_bins),
        "ambiguous_bin_fraction":
            len(ambig_bins) / len(bin_stats) if len(bin_stats) else np.nan,
        "ambiguous_transition_fraction":
            ambig_bins["n"].sum() / bin_stats["n"].sum() if len(bin_stats) else np.nan,
        "PBR_weighted": PBR,
        "overall_test_accuracy_state_only": overall_acc,
        "overall_test_auc_state_only": overall_auc,
        "ambiguous_bin_test_accuracy": amb_acc,
        "PIM": PIM,
        "majority_baseline_accuracy_in_ambiguous_bins": majority_baseline_acc,
        "model_minus_majority_accuracy": majority_gap,
        "strong_ambiguity_bins_minority_ge_25pct":
            int((ambig_bins["minority_frac"] >= 0.25).sum()) if len(ambig_bins) else 0,
        "very_strong_ambiguity_bins_minority_ge_40pct":
            int((ambig_bins["minority_frac"] >= 0.40).sum()) if len(ambig_bins) else 0,
    }])

    print(f"\n===== SUMMARY: {modality} =====")
    print(summary.to_string(index=False))
    if len(ambig_bins):
        print(f"\n===== AMBIGUOUS BINS: {modality} =====")
        print(ambig_bins.to_string(index=False))

    # ---- 11) figures ----
    mod_lower = modality.lower()

    # bin_branches stacked bar
    plt.figure(figsize=(10, 5))
    plt.bar(range(len(bin_stats)), bin_stats["n_progress"], label="Progression")
    plt.bar(
        range(len(bin_stats)), bin_stats["n_response"],
        bottom=bin_stats["n_progress"], label="Response",
    )
    plt.xlabel("Matched-state bins (low to high lesion proxy)")
    plt.ylabel("Number of transitions")
    plt.title(f"{modality}: opposite prognosis branches within matched observed states")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_dir / f"paper1_bin_branches_{mod_lower}.png",
        dpi=200, bbox_inches="tight",
    )
    plt.close()

    # state vs. future scatter
    plt.figure(figsize=(7, 5))
    plt.scatter(test["lesion_proxy"], test["delta_y"], alpha=0.45, label="Actual Δy")
    grid = np.linspace(test["lesion_proxy"].min(), test["lesion_proxy"].max(), 200)
    grid_prob = clf.predict_proba(grid.reshape(-1, 1))[:, 1]
    delta_scale = np.nanmax(np.abs(test["delta_y"])) if len(test) else 1.0
    plt.plot(
        grid, (grid_prob - 0.5) * 2 * delta_scale,
        linewidth=2, label="Pooled state-only branch tendency",
    )
    plt.xlabel("Observed lesion state (lesion proxy)")
    plt.ylabel("Next-step trajectory Δy")
    plt.title(f"{modality}: same observed state, divergent future trajectories")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        output_dir / f"paper1_state_vs_future_{mod_lower}.png",
        dpi=200, bbox_inches="tight",
    )
    plt.close()

    # ---- 12) save CSVs ----
    summary.to_csv(output_dir / f"paper1_summary_{mod_lower}.csv", index=False)
    bin_stats.to_csv(output_dir / f"paper1_bin_stats_{mod_lower}.csv", index=False)
    ambig_bins.to_csv(output_dir / f"paper1_ambiguous_bins_{mod_lower}.csv", index=False)
    transitions.to_csv(output_dir / f"paper1_transitions_{mod_lower}.csv", index=False)
    test.to_csv(output_dir / f"paper1_test_predictions_{mod_lower}.csv", index=False)

    print(f"\nSaved files for {modality} to {output_dir}")

    # cleanup for memory
    del scan_index, transitions, train, test, proxies, bin_stats, ambig_bins
    gc.collect()


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, required=True,
                    help="Path to Yale-Brain-Mets-Longitudinal directory "
                         "(containing YG_* patient subfolders)")
    ap.add_argument("--modality", type=str, required=True,
                    choices=["FLAIR", "POST", "T2", "PRE"],
                    help="MRI sequence to process")
    ap.add_argument("--output-dir", type=Path, default=Path("./paper1_outputs"),
                    help="Output directory for CSVs and figures")
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.data_dir.is_dir():
        print(f"ERROR: data directory not found: {args.data_dir}", file=sys.stderr)
        sys.exit(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_modality(args.data_dir, args.modality, args.output_dir, DEFAULTS)
    print("\nDone.")


if __name__ == "__main__":
    main()
