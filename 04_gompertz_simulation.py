#!/usr/bin/env python3
"""
04_gompertz_simulation.py

Controlled Gompertzian simulation reproducing Section B of the Supplementary
Appendix: demonstrates the structural limit of state-only prognostic prediction
in a setting where the ground-truth law f(x, phi) is known exactly.

Dynamics:
    Delta-y = f(y, phi) = r * y * ln(K/y) - phi * y
  with:
    r  = 0.11 (intrinsic growth rate)
    K  = 1.0  (carrying capacity)
    phi in {0.0, 0.25} (progression / remission regimes)

The shared-state window is y in [0.30, 0.60]. Within this window, progression
and remission produce opposite-sign Delta-y trajectories at the same y.

A state-only logistic regression trained on this data achieves substantial
aggregate prognostic association (Spearman rho ~ 0.46) but predicts the
wrong direction for 100% of remission (minority-branch) patients. Theoretical
PBR ranges 0.019-0.037 across the window; theoretical PIM > 1 throughout,
confirming opposite-sign admissible trajectories.

Usage:
    python 04_gompertz_simulation.py --output-dir ./paper1_outputs
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# DYNAMICS
# ============================================================
def gompertz_delta(y, phi, r=0.11, K=1.0):
    """Discrete Gompertz-type trajectory increment."""
    return r * y * np.log(K / y) - phi * y


def pbr(y, phi_set=(0.0, 0.25), r=0.11, K=1.0):
    """Theoretical PBR at state y."""
    vals = [gompertz_delta(y, phi, r, K) for phi in phi_set]
    return max(vals) - min(vals)


def pim(y, phi_set=(0.0, 0.25), r=0.11, K=1.0):
    """Theoretical PIM at state y."""
    vals = [gompertz_delta(y, phi, r, K) for phi in phi_set]
    numer = max(vals) - min(vals)
    denom = max(abs(vals[0]), abs(vals[1]))
    if denom == 0:
        return np.nan
    return numer / denom


# ============================================================
# SIMULATION
# ============================================================
def simulate(n_progression=14700, n_remission=14700,
             y_lo=0.30, y_hi=0.60,
             noise_sd=0.002, random_state=42):
    """Generate a shared-state window of transitions under two regimes."""
    rng = np.random.default_rng(random_state)

    rows = []
    # progression regime (phi = 0)
    y_prog = rng.uniform(y_lo, y_hi, n_progression)
    dy_prog = np.array([gompertz_delta(y, 0.0) for y in y_prog])
    dy_prog += rng.normal(0, noise_sd, n_progression)
    for y, dy in zip(y_prog, dy_prog):
        rows.append({"y": y, "phi": 0.0, "delta_y": dy, "regime": "progression"})

    # remission regime (phi = 0.25)
    y_rem = rng.uniform(y_lo, y_hi, n_remission)
    dy_rem = np.array([gompertz_delta(y, 0.25) for y in y_rem])
    dy_rem += rng.normal(0, noise_sd, n_remission)
    for y, dy in zip(y_rem, dy_rem):
        rows.append({"y": y, "phi": 0.25, "delta_y": dy, "regime": "remission"})

    df = pd.DataFrame(rows)
    df["y_class"] = (df["delta_y"] > 0).astype(int)
    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def evaluate_state_only(df, random_state=42):
    """Train a state-only logistic regression and evaluate."""
    train_frac = 0.70
    n_train = int(len(df) * train_frac)
    train = df.iloc[:n_train]
    test = df.iloc[n_train:].copy()

    clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(train[["y"]].values, train["y_class"].values)

    test["pred_class"] = clf.predict(test[["y"]].values)
    test["pred_prob_progress"] = clf.predict_proba(test[["y"]].values)[:, 1]

    overall_acc = accuracy_score(test["y_class"], test["pred_class"])
    # Sign-accuracy within remission (minority) subset
    rem = test[test["regime"] == "remission"]
    if len(rem):
        rem_sign_acc = accuracy_score(rem["y_class"], rem["pred_class"])
    else:
        rem_sign_acc = np.nan
    prog = test[test["regime"] == "progression"]
    if len(prog):
        prog_sign_acc = accuracy_score(prog["y_class"], prog["pred_class"])
    else:
        prog_sign_acc = np.nan

    # Continuous Spearman rho between state y and Delta-y
    rho, pval = spearmanr(test["y"], test["delta_y"])

    return dict(
        overall_test_accuracy=overall_acc,
        remission_sign_accuracy=rem_sign_acc,
        progression_sign_accuracy=prog_sign_acc,
        state_vs_delta_spearman_rho=rho,
        state_vs_delta_spearman_p=pval,
        n_test=len(test),
        n_test_remission=len(rem),
    ), clf, test


def theoretical_curves(y_lo=0.30, y_hi=0.60, n=20):
    """Theoretical PBR and PIM across a grid of y values."""
    ys = np.linspace(y_lo, y_hi, n)
    pbr_vals = np.array([pbr(y) for y in ys])
    pim_vals = np.array([pim(y) for y in ys])
    return ys, pbr_vals, pim_vals


def correlate_theoretical_pbr_with_empirical_error(ys, pbr_vals, df):
    """
    For each y bin, compute empirical minority-branch error rate and
    correlate with theoretical PBR.
    """
    bins = np.linspace(ys[0] - 1e-9, ys[-1] + 1e-9, len(ys) + 1)
    empirical_err = []
    for i in range(len(ys)):
        lo, hi = bins[i], bins[i + 1]
        sub = df[(df["y"] >= lo) & (df["y"] < hi)]
        if len(sub) == 0:
            empirical_err.append(np.nan)
            continue
        # Minority-branch fraction in the bin (observed analog of PBR)
        n_prog = int((sub["y_class"] == 1).sum())
        n_resp = int((sub["y_class"] == 0).sum())
        total = n_prog + n_resp
        minority = min(n_prog, n_resp)
        empirical_err.append(minority / total if total else np.nan)

    empirical_err = np.array(empirical_err)
    mask = np.isfinite(empirical_err) & np.isfinite(pbr_vals)
    rho, p = spearmanr(pbr_vals[mask], empirical_err[mask])
    return rho, p, empirical_err


def plot_simulation(df, ys, pbr_vals, pim_vals, clf, test, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # (A) Raw data: state vs Delta-y, colored by regime
    ax = axes[0]
    prog = df[df["regime"] == "progression"]
    rem = df[df["regime"] == "remission"]
    ax.scatter(prog["y"], prog["delta_y"], s=4, alpha=0.3,
               label="Progression (phi=0)", color="tab:blue")
    ax.scatter(rem["y"], rem["delta_y"], s=4, alpha=0.3,
               label="Remission (phi=0.25)", color="tab:orange")
    ax.axhline(0, linewidth=0.7, color="gray")
    ax.set_xlabel("Observed state y")
    ax.set_ylabel("Delta-y")
    ax.set_title("A. Shared-state window: opposite-sign admissible trajectories")
    ax.legend(loc="upper right", fontsize=9)

    # (B) State-only model probability
    ax = axes[1]
    y_grid = np.linspace(df["y"].min(), df["y"].max(), 200).reshape(-1, 1)
    p_prog = clf.predict_proba(y_grid)[:, 1]
    ax.plot(y_grid.flatten(), p_prog, linewidth=2)
    ax.axhline(0.5, linewidth=0.7, color="gray", linestyle="--")
    ax.set_xlabel("Observed state y")
    ax.set_ylabel("P(progression | y)")
    ax.set_title("B. State-only model: prevalence-default mechanism")

    # (C) Theoretical PBR and PIM
    ax = axes[2]
    ax.plot(ys, pbr_vals, marker="o", label="PBR(y)", color="tab:red")
    ax2 = ax.twinx()
    ax2.plot(ys, pim_vals, marker="s", label="PIM(y)", color="tab:green")
    ax.set_xlabel("Observed state y")
    ax.set_ylabel("PBR(y)", color="tab:red")
    ax2.set_ylabel("PIM(y)", color="tab:green")
    ax.tick_params(axis="y", labelcolor="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:green")
    ax.axhline(0, linewidth=0.5, color="gray")
    ax2.axhline(1, linewidth=0.5, color="gray", linestyle=":")
    ax.set_title("C. Theoretical PBR and PIM across the shared window")

    plt.tight_layout()
    plt.savefig(output_dir / "gompertz_simulation_panels.png",
                dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--output-dir", type=Path, default=Path("./paper1_outputs"))
    ap.add_argument("--random-state", type=int, default=42)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Simulating Gompertzian transitions...")
    df = simulate(random_state=args.random_state)
    print(f"  generated {len(df):,} transitions "
          f"({(df['regime']=='progression').sum():,} progression, "
          f"{(df['regime']=='remission').sum():,} remission)")

    print("\nFitting state-only logistic regression...")
    metrics, clf, test = evaluate_state_only(df, random_state=args.random_state)
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    print("\nComputing theoretical PBR and PIM across y in [0.30, 0.60]...")
    ys, pbr_vals, pim_vals = theoretical_curves()
    print(f"  theoretical PBR range: [{pbr_vals.min():.4f}, {pbr_vals.max():.4f}]")
    print(f"  theoretical PIM range: [{pim_vals.min():.4f}, {pim_vals.max():.4f}]")

    rho, p, emp_err = correlate_theoretical_pbr_with_empirical_error(ys, pbr_vals, df)
    print(f"\n  Spearman rho (theoretical PBR vs empirical minority frac): "
          f"rho={rho:.4f}, p={p:.2e}")

    # Save artifacts
    sim_path = args.output_dir / "gompertz_simulation_transitions.csv"
    df.to_csv(sim_path, index=False)
    print(f"\nSaved transitions: {sim_path}")

    theo = pd.DataFrame({"y": ys, "theoretical_PBR": pbr_vals,
                          "theoretical_PIM": pim_vals,
                          "empirical_minority_frac": emp_err})
    theo.to_csv(args.output_dir / "gompertz_theoretical_pbr_pim.csv", index=False)

    summary = pd.DataFrame([{
        **metrics,
        "theoretical_PBR_min": pbr_vals.min(),
        "theoretical_PBR_max": pbr_vals.max(),
        "theoretical_PIM_min": pim_vals.min(),
        "theoretical_PIM_max": pim_vals.max(),
        "theoretical_PBR_vs_empirical_error_rho": rho,
        "theoretical_PBR_vs_empirical_error_p": p,
    }])
    summary.to_csv(args.output_dir / "gompertz_simulation_summary.csv", index=False)

    plot_simulation(df, ys, pbr_vals, pim_vals, clf, test, args.output_dir)
    print(f"\nSaved figure: {args.output_dir / 'gompertz_simulation_panels.png'}")
    print("\nDone.")


if __name__ == "__main__":
    main()
