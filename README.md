# Pre-Deployment Diagnostics for AI-Assisted Prognostic Prediction Using the Yale Brain Metastases Longitudinal Data

Code and analysis artifacts accompanying:

> Ewing MA. **Pre-Deployment Diagnostics for AI-Assisted Prognostic Prediction Using the Yale Brain Metastases Longitudinal Data.** *NEJM AI* (submitted, 2026).

Author: M. Antony Ewing, PhD — Conquer Medical Research, New York, NY
ORCID: [0009-0005-1550-1718](https://orcid.org/0009-0005-1550-1718)
Correspondence: mae@conquermedical.health

---

## Summary

This repository contains the code, derived data, and figures for an empirical demonstration that present-state imaging AI, under the conditions documented for the Yale Brain Metastases Longitudinal cohort (1,430 patients, 11,892 MRI studies, four sequences), cannot reliably resolve trajectory direction when the observed state is compatible with multiple admissible futures. The manuscript introduces two pre-deployment diagnostics — **Prognostic Blindness Risk (PBR)** and **Prognosis Indeterminacy Measure (PIM)** — that identify, before clinical deployment, the regions in which such predictions should and should not be trusted.

Headline empirical results (see manuscript Tables 1–2):

- Weighted PBR across four MRI sequences: **0.30–0.35** (mean 0.33, SD 0.01).
- Approximately **one in three patients** at matched observed states followed the opposite trajectory from the majority.
- A nonlinear multilayer perceptron did **not exceed majority-branch guessing** in ambiguous bins in any modality (MLP − Majority range: **−0.014 to +0.001**, across three patient-level random splits).
- PBR stability across 16 modality × bin-count configurations: range **[0.299, 0.353]**, coefficient of variation **4.3%**.

---

## Repository structure

```
.
├── README.md                         this file
├── LICENSE                           MIT
├── CITATION.cff                      citation metadata
├── requirements.txt                  Python package pins
├── .gitignore
│
├── scripts/                          analysis pipeline
│   ├── 01_pipeline_lesion_proxy_and_bins.py     main Yale pipeline
│   ├── 02_mlp_neural_network.py                 Table 2 MLP analysis
│   ├── 03_pbr_sensitivity_sweep.py              PBR stability, Figure S1
│   └── 04_gompertz_simulation.py                Supplementary Appendix Section B
│
├── data/                             pre-computed derived tables
│   ├── paper1_summary_<modality>.csv            one-row summary per modality
│   ├── paper1_bin_stats_<modality>.csv          all 8 state bins per modality
│   ├── paper1_ambiguous_bins_<modality>.csv     subset where minority ≥ 10%
│   ├── paper1_transitions_<modality>.csv        all patient-level transitions
│   ├── paper1_test_predictions_<modality>.csv   held-out test predictions
│   └── paper1_pbr_sensitivity_matrix.csv        4 × 4 PBR sweep
│
├── figures/                          main-text and supplementary figures
│   ├── paper1_bin_branches_<modality>.png
│   ├── paper1_state_vs_future_<modality>.png
│   ├── Figure_S1_PBR_sensitivity.png
│   └── Figure_S2_nonflair_branches.png
│
└── supplementary/
    ├── Ewing_NEJMAI_Paper1_Supplementary_Appendix.docx
    ├── Figure_S1_PBR_sensitivity.png
    └── Figure_S2_nonflair_branches.png
```

---

## Raw data access

The raw MRI data are **not redistributed in this repository.** They are publicly available through The Cancer Imaging Archive (TCIA) under the Yale Brain Metastases Longitudinal collection:

- TCIA collection page: <https://www.cancerimagingarchive.net/collection/yale-brain-mets-longitudinal/>
- Reference: Clark K, Vendt B, Smith K, et al. The Cancer Imaging Archive (TCIA): maintaining and operating a public information repository. *J Digit Imaging.* 2013;26(6):1045–1057. DOI: [10.1007/s10278-013-9622-7](https://doi.org/10.1007/s10278-013-9622-7)

After download, the expected directory layout is:

```
Yale-Brain-Mets-Longitudinal/
├── YG_<patient_id_1>/
│   ├── <date>/
│   │   ├── YG_<patient_id_1>_<date>_<time>_FLAIR.nii.gz
│   │   ├── YG_<patient_id_1>_<date>_<time>_POST.nii.gz
│   │   ├── YG_<patient_id_1>_<date>_<time>_T2.nii.gz
│   │   └── YG_<patient_id_1>_<date>_<time>_PRE.nii.gz
│   └── <date>/ …
├── YG_<patient_id_2>/ …
└── …
```

No clinical annotations, treatment histories, or molecular labels are included in this collection; this is a deliberate feature of the empirical design (see Methods and Limitations in the manuscript).

---

## Installation

Python 3.10+ is required (3.12 recommended). To install dependencies:

```bash
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
nibabel>=5.2
numpy>=1.24
pandas>=2.0
scipy>=1.11
scikit-learn>=1.5
matplotlib>=3.7
tqdm>=4.65
Pillow>=10.0
```

---

## Reproduction

### Step 1. Extract lesion proxy and compute PBR per modality

Run once per modality (FLAIR, POST, T2, PRE). This step reads NIfTI volumes, extracts the scalar lesion-burden proxy from each, builds consecutive-scan transitions, bins them, computes PBR, and fits a patient-level-split logistic regression.

```bash
DATA=/path/to/Yale-Brain-Mets-Longitudinal
OUT=./paper1_outputs

for MOD in FLAIR POST T2 PRE; do
    python scripts/01_pipeline_lesion_proxy_and_bins.py \
        --data-dir "$DATA" \
        --modality $MOD \
        --output-dir "$OUT"
done
```

Approximate runtime on a single workstation: **~20 minutes per modality** (~80 minutes total). Each modality produces five CSVs and two PNGs, written to `$OUT`.

### Step 2. MLP neural network evaluation (Table 2)

Uses the transitions CSVs from Step 1. Runs the two-hidden-layer MLP (32, 16 units; ReLU; Adam; early stopping) against logistic regression and a majority-branch baseline, across three patient-level random seeds.

```bash
for MOD in FLAIR POST T2 PRE; do
    python scripts/02_mlp_neural_network.py \
        --transitions-dir "$OUT" \
        --modality $MOD \
        --output-dir "$OUT"
done
```

Produces `paper1_table2_per_split_<modality>.csv` and `paper1_table2_summary_<modality>.csv` for each modality.

### Step 3. PBR sensitivity sweep (Supplementary Figure S1)

```bash
python scripts/03_pbr_sensitivity_sweep.py \
    --transitions-dir "$OUT" \
    --output-dir "$OUT"
```

Produces `paper1_pbr_sensitivity_sweep.csv`, `paper1_pbr_sensitivity_matrix.csv`, `paper1_pbr_sensitivity_stats.csv`, and the Figure S1 heatmap PNG.

### Step 4. Gompertzian simulation (Supplementary Appendix Section B)

Self-contained; no raw data required.

```bash
python scripts/04_gompertz_simulation.py --output-dir "$OUT"
```

Produces the simulated transitions, theoretical PBR/PIM curves, and a three-panel diagnostic figure.

---

## Pre-computed outputs

To allow inspection without running the full pipeline, the `data/` and `figures/` directories contain the pre-computed CSVs and figures from the analysis reported in the manuscript. These were generated on Python 3.12 with scikit-learn 1.5 using the exact parameter settings defined in `scripts/01_pipeline_lesion_proxy_and_bins.py` and `scripts/02_mlp_neural_network.py`.

---

## Methods quick reference

**Lesion proxy.** Scalar summary per scan: Gaussian smoothing (σ=0.5) → robust z-score (median, MAD×1.4826) → threshold at z=3 with multi-threshold fallback (z=2, z=1.5) → connected-component labelling with minimum component size 20 → integration of component volume × mean intensity. See `scripts/01_pipeline_lesion_proxy_and_bins.py::refined_lesion_proxy` for the exact implementation.

**Transitions.** Consecutive-scan pairs within 180 days, per patient, after excluding the weakest 20% of |Δy| values (deadzone filter).

**Bins and PBR.** 8 equipopulated quantile bins of the lesion proxy. A bin is **ambiguous** if the minority-branch fraction ≥ 10% with n ≥ 5. PBR is the n-weighted mean minority fraction across ambiguous bins.

**Models.**
- Logistic regression: single feature (lesion proxy), `max_iter=1000`.
- MLP: `hidden_layer_sizes=(32, 16)`, ReLU, Adam (`learning_rate_init=0.001`), `alpha=0.0001`, `early_stopping=True` with `validation_fraction=0.10` and `n_iter_no_change=10`, `max_iter=500`.
- Majority baseline: per ambiguous bin, predict whichever class is larger.

**Splits.** `GroupShuffleSplit(test_size=0.30)` with `groups=patient_id` — no patient appears in both the train and test set. Table 2 averages three seeds: **42, 43, 44**.

**PIM.** 1 − (directional accuracy of the state-only model in ambiguous bins).

Full definitions, proofs (Propositions A0–A7), the Gompertzian simulation, a worked example, and implementation details are in `supplementary/Ewing_NEJMAI_Paper1_Supplementary_Appendix.docx`.

---

## Data dictionaries

### `paper1_transitions_<modality>.csv`

| Column | Description |
|---|---|
| `patient_id` | Yale cohort patient identifier (`YG_*`) |
| `lesion_proxy` | Scalar lesion-burden proxy at scan *t* |
| `delta_y` | Proxy at scan *t+1* minus proxy at scan *t* |
| `gap_days` | Days between scans *t* and *t+1* |
| `y_class` | 1 if `delta_y > 0` (progression), 0 otherwise |
| `state_bin` | Quantile bin identifier of `lesion_proxy` |

### `paper1_bin_stats_<modality>.csv`

One row per state bin. Columns: `state_bin`, `n`, `n_progress`, `n_response`, `majority_frac`, `minority_frac`, `ambiguous`.

### `paper1_summary_<modality>.csv`

One row. Contains PBR, PIM, accuracy, AUC, majority-baseline, and the MLP − majority gap, among other summary statistics. Column names are self-documenting.

### `paper1_test_predictions_<modality>.csv`

Held-out test-set predictions for the state-only logistic regression. Columns include `patient_id`, `lesion_proxy`, `delta_y`, `y_class`, `state_bin`, `pred_class`, `pred_prob_progress`.

### `paper1_pbr_sensitivity_matrix.csv`

4 modalities × 4 bin counts (6, 8, 10, 12). Values are weighted PBR.

---

## Known limitations and scope

This repository and the accompanying manuscript demonstrate a **structural limitation** of state-only imaging AI in the generic oncology case. The analysis does not claim that all AI-assisted prognosis is unreliable, nor that richer observation can never resolve directional ambiguity. Specifically:

1. The lesion proxy is an automated intensity-based summary, not a radiologist's structured assessment. This is a deliberate choice to match the theoretical framework (predictor `h(x; θ)` under present-state inputs). Structural findings persist in the raw transitions prior to proxy construction.

2. Transitions may include multiple observations per patient; patient-level splitting mitigates but does not eliminate within-patient correlation.

3. The Yale data do not include treatment histories, molecular data, or clinical annotations. The empirical finding is that PBR is large even in their absence; a full-context dataset might show lower PBR in the two-case framework described in the manuscript.

4. The manuscript addresses **prognostic prediction under fixed-trajectory assumptions.** It does not address how an effective intervention alters the trajectory itself — that is the subject of a companion preprint using the same Yale cohort ([10.2139/ssrn.6555030](https://doi.org/10.2139/ssrn.6555030)).

---

## Licence

MIT Licence. See `LICENSE`.

---

## Citing

If you use this code or derived data, please cite the manuscript. A `CITATION.cff` is provided for GitHub integration.

```bibtex
@article{Ewing2026_Prognostic_Limits_Yale,
  author  = {Ewing, M. Antony},
  title   = {Pre-Deployment Diagnostics for AI-Assisted Prognostic Prediction
             Using the Yale Brain Metastases Longitudinal Data},
  journal = {NEJM AI},
  year    = {2026},
  note    = {Submitted}
}
```

---

## Contact

For questions about the methods or code: **mae@conquermedical.health**.
For TCIA data access issues: contact TCIA support at <https://www.cancerimagingarchive.net/about/contact/>.
