#!/usr/bin/env python3
"""
02_mlp_neural_network.py

Multilayer perceptron (MLP) neural network analysis for Table 2 of the paper.

For each MRI modality, this script:
  1. Loads the pre-computed transitions CSV (output of 01_pipeline_lesion_proxy_and_bins.py)
  2. Runs patient-level-split train/test across 3 random seeds (42, 43, 44)
  3. For each seed, fits THREE models on the lesion proxy:
        - Logistic regression
        - MLP (two hidden layers: 32, 16; ReLU; Adam; early stopping)
        - Majority-branch baseline (per ambiguous bin)
  4. Computes directional accuracy in ambiguous bins for each model
  5. Reports mean +/- SD across the 3 splits (this is Table 2 of the paper)

The key empirical result is that the MLP does NOT exceed majority-branch
guessing in ambiguous regions (MLP - Majority range: -0.014 to +0.001).
This supports the theoretical claim that added model capacity cannot
resolve the directional task when observed state alone is compatible
with both outcomes.

Ewing MA. Pre-Deployment Diagnostics for AI-Assisted Prognostic Prediction
Using the Yale Brain Metastases Longitudinal Data. NEJM AI (submitted).

Usage:
    python 02_mlp_neural_network.py \\
        --transitions-dir ./paper1_outputs \\
        --modality FLAIR \\
        --output-dir ./paper1_outputs

Run once per modality (FLAIR, POST, T2, PRE). Outputs a table2_<modality>.csv
with mean and SD across the three random seeds.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


# ============================================================
# MLP SPECIFICATION (matches Table 2 in the paper)
# ============================================================
MLP_KWARGS = dict(
    hidden_layer_sizes=(32, 16),     # two hidden layers
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=0.0001,                     # L2 regularization
    batch_size="auto",
    max_iter=500,
    early_stopping=True,              # hold out validation for early stop
    validation_fraction=0.10,
    n_iter_no_change=10,
    tol=1e-4,
    shuffle=True,
)


# ============================================================
# HELPERS
# ============================================================
def load_transitions(transitions_dir, modality):
    """Load transitions CSV produced by 01_pipeline_lesion_proxy_and_bins.py."""
    path = transitions_dir / f"paper1_transitions_{modality.lower()}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Transitions file not found: {path}\n"
            f"Run 01_pipeline_lesion_proxy_and_bins.py for {modality} first."
        )
    df = pd.read_csv(path)
    # Normalize state_bin to string in case it was written as integer
    if "state_bin" in df.columns:
        df["state_bin"] = df["state_bin"].astype(str)
    return df


def identify_ambiguous_bins(transitions, min_bin_n=5, ambig_thr=0.10):
    """
    Reproduce the ambiguous-bin set from transitions.
    This must use the same bin assignments present in transitions["state_bin"].
    """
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
            "majority_class": 1 if n_prog >= n_resp else 0,
            "ambiguous": (minority / total >= ambig_thr) if total else False,
        })
    bin_stats = pd.DataFrame(bin_stats)
    ambig_bins = bin_stats[
        bin_stats["ambiguous"] & (bin_stats["n"] >= min_bin_n)
    ].copy()
    return bin_stats, ambig_bins


def train_and_score(
    transitions, ambig_bins, test_size, random_state, features=("lesion_proxy",)
):
    """
    One train/test evaluation run.

    Returns a dict with ambiguous-bin accuracy for logistic, MLP, and majority.
    """
    gss = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(
        gss.split(transitions, groups=transitions["patient_id"])
    )
    train = transitions.iloc[train_idx].copy()
    test = transitions.iloc[test_idx].copy()

    # Standardize inputs using training-fold statistics only
    X_cols = list(features)
    scaler = StandardScaler().fit(train[X_cols])
    X_train = scaler.transform(train[X_cols])
    X_test = scaler.transform(test[X_cols])
    y_train = train["y_class"].values
    y_test = test["y_class"].values

    # ---- Logistic regression ----
    logit = LogisticRegression(max_iter=1000, random_state=random_state)
    logit.fit(X_train, y_train)
    test["logit_pred"] = logit.predict(X_test)

    # ---- Multilayer perceptron (Table 2 specification) ----
    mlp = MLPClassifier(random_state=random_state, **MLP_KWARGS)
    mlp.fit(X_train, y_train)
    test["mlp_pred"] = mlp.predict(X_test)

    # ---- Majority-branch baseline (per ambiguous bin) ----
    majority_map = dict(
        zip(ambig_bins["state_bin"], ambig_bins["majority_class"])
    )
    test["majority_pred"] = test["state_bin"].map(majority_map)

    # Restrict evaluation to ambiguous bins (the comparison the paper makes)
    test_amb = test[test["state_bin"].isin(ambig_bins["state_bin"])].copy()

    if len(test_amb) == 0:
        return dict(
            seed=random_state,
            n_test_ambig=0,
            logit_acc=np.nan,
            mlp_acc=np.nan,
            majority_acc=np.nan,
            mlp_minus_majority=np.nan,
        )

    # Drop rows where majority_pred is NaN (e.g., bins in test that
    # the majority baseline doesn't define — should not happen after the
    # isin() filter above, but defensive)
    test_amb = test_amb.dropna(subset=["majority_pred"]).copy()
    test_amb["majority_pred"] = test_amb["majority_pred"].astype(int)

    logit_acc = accuracy_score(test_amb["y_class"], test_amb["logit_pred"])
    mlp_acc = accuracy_score(test_amb["y_class"], test_amb["mlp_pred"])
    majority_acc = accuracy_score(test_amb["y_class"], test_amb["majority_pred"])

    return dict(
        seed=random_state,
        n_test_ambig=int(len(test_amb)),
        logit_acc=float(logit_acc),
        mlp_acc=float(mlp_acc),
        majority_acc=float(majority_acc),
        mlp_minus_majority=float(mlp_acc - majority_acc),
    )


def run_modality(transitions_dir, modality, output_dir, test_size=0.30):
    print(f"\n{'=' * 60}")
    print(f"  MLP EVALUATION: {modality}")
    print(f"{'=' * 60}")

    transitions = load_transitions(transitions_dir, modality)
    print(f"Loaded {len(transitions):,} transitions from "
          f"{transitions['patient_id'].nunique():,} patients")

    bin_stats, ambig_bins = identify_ambiguous_bins(transitions)
    print(f"Ambiguous bins: {len(ambig_bins)}/{len(bin_stats)}")

    # Three independent splits with seeds 42, 43, 44 (as reported in Table 2)
    seeds = [42, 43, 44]
    per_split = []
    for seed in seeds:
        print(f"\n  seed={seed} ...")
        result = train_and_score(
            transitions, ambig_bins,
            test_size=test_size, random_state=seed,
        )
        per_split.append(result)
        print(f"    logistic = {result['logit_acc']:.4f}  "
              f"MLP = {result['mlp_acc']:.4f}  "
              f"majority = {result['majority_acc']:.4f}  "
              f"MLP - maj = {result['mlp_minus_majority']:+.4f}")

    per_split_df = pd.DataFrame(per_split)

    # Summary: mean +/- SD across seeds
    def msd(col):
        return f"{per_split_df[col].mean():.3f} ± {per_split_df[col].std():.3f}"

    summary = pd.DataFrame([{
        "modality": modality,
        "n_seeds": len(seeds),
        "Logistic": msd("logit_acc"),
        "MLP": msd("mlp_acc"),
        "Majority": msd("majority_acc"),
        "MLP_minus_Majority_mean": per_split_df["mlp_minus_majority"].mean(),
        "MLP_minus_Majority_std": per_split_df["mlp_minus_majority"].std(),
        "logit_mean": per_split_df["logit_acc"].mean(),
        "logit_std": per_split_df["logit_acc"].std(),
        "mlp_mean": per_split_df["mlp_acc"].mean(),
        "mlp_std": per_split_df["mlp_acc"].std(),
        "majority_mean": per_split_df["majority_acc"].mean(),
        "majority_std": per_split_df["majority_acc"].std(),
    }])

    print(f"\n===== TABLE 2 ROW FOR {modality} =====")
    print(summary[["Logistic", "MLP", "Majority", "MLP_minus_Majority_mean"]].to_string(index=False))

    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    per_split_df.to_csv(
        output_dir / f"paper1_table2_per_split_{modality.lower()}.csv",
        index=False,
    )
    summary.to_csv(
        output_dir / f"paper1_table2_summary_{modality.lower()}.csv",
        index=False,
    )
    print(f"\nSaved:")
    print(f"  {output_dir / f'paper1_table2_per_split_{modality.lower()}.csv'}")
    print(f"  {output_dir / f'paper1_table2_summary_{modality.lower()}.csv'}")


def parse_args():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--transitions-dir", type=Path, required=True,
                    help="Directory containing paper1_transitions_<modality>.csv "
                         "produced by 01_pipeline_lesion_proxy_and_bins.py")
    ap.add_argument("--modality", type=str, required=True,
                    choices=["FLAIR", "POST", "T2", "PRE"],
                    help="MRI sequence to evaluate")
    ap.add_argument("--output-dir", type=Path, default=Path("./paper1_outputs"),
                    help="Output directory for Table 2 CSVs")
    ap.add_argument("--test-size", type=float, default=0.30,
                    help="Test fraction for GroupShuffleSplit (default 0.30)")
    return ap.parse_args()


def main():
    args = parse_args()
    if not args.transitions_dir.is_dir():
        print(f"ERROR: transitions directory not found: {args.transitions_dir}",
              file=sys.stderr)
        sys.exit(1)
    run_modality(
        args.transitions_dir, args.modality,
        args.output_dir, test_size=args.test_size,
    )
    print("\nDone.")


if __name__ == "__main__":
    main()
