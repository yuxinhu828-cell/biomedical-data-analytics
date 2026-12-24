# Biomedical Data Analytics — Data Integrity & Symptom Classification

**Biomedical data analysis · Data quality · Reproducible ML · Responsible AI**

An exploratory study of structured symptom and demographic data with three recorded labels: ME/CFS, depression, and comorbidity. The project investigates whether apparently strong machine-learning performance reflects a robust signal—or dependence on predictors that may overlap with how labels were defined.

> **Key finding:** A model using all 15 predictors achieved perfect classification on the internal holdout. Removing five symptom-related predictors reduced macro F1 from **1.000 to 0.345** and macro ROC AUC from **1.000 to 0.495**. This is evidence of sensitivity to feature definition and possible target leakage, **not evidence of diagnostic accuracy or clinical utility**.

![Full-feature versus reduced-feature sensitivity analysis](figures/sensitivity-analysis.svg)

## Data integrity audit

| Check | Result |
|---|---:|
| Observations / predictors | 810 / 15 |
| Numeric / categorical predictors | 10 / 5 |
| Recorded outcome classes | 3 |
| Missing predictor values | 321 of 12,150 (2.64%) |
| Predictors with missing values | 12 of 15 |
| Missing outcome labels | 0 |
| Exact duplicate feature records | 0 |
| Invalid numeric values / defined range review flags | 0 / 0 |

![Dataset class distribution and missingness](figures/data-quality.svg)

The audit screens the supplied coursework CSV for schema, missingness, duplicate feature vectors, invalid types, and selected range anomalies. These are structural checks; they do not establish source provenance, participant independence or label validity.

## Reproducible analysis

1. Reserve a **stratified 20% holdout** (648 development, 162 holdout observations; seed 42).
2. Within the development data, perform **five-fold stratified cross-validation** across **23 candidate configurations**: majority baseline, multinomial logistic regression, CART, and random forest.
3. Fit numeric median imputation and scaling, and categorical encoding (including unknown/missing levels), separately within each training fold. No holdout statistics inform preprocessing or model selection.
4. Select by mean CV macro F1; refit the winning configuration on the development set and evaluate the holdout with class-level precision/recall/F1, confusion matrix, and score-based one-vs-rest ROC AUC.
5. Conduct a **post-hoc feature-exclusion sensitivity analysis**, using the same split and training-only model selection. The original holdout has already been inspected, so this is explicitly exploratory—not a fresh external validation.

### Training-only cross-validation (full feature set)

![Cross-validation model comparison with fold variability](figures/cross-validation.svg)

| Model family | Full features, CV macro F1 | Reduced features, CV macro F1 |
|---|---:|---:|
| Majority baseline | 0.191 | 0.191 |
| Multinomial logistic | 0.889 | 0.291 |
| Decision tree | 0.991 | 0.319 |
| Random forest | 0.991 | 0.322 |

The full-feature decision tree and random forest tied on the development criterion; the deterministic candidate order favors the simpler tree. The selected tree used brain fog level, PHQ-9 score and PEM presence in its splits.

### Holdout interpretation

| Metric | Full 15 predictors | Reduced 10 predictors (exploratory) |
|---|---:|---:|
| Selected model | Decision tree | Random forest |
| Accuracy | 100.0% | 37.0% |
| Accuracy, Wilson 95% interval | 97.7–100.0% | 30.0–44.7% |
| Macro F1 | 1.000 | 0.345 |
| Macro recall | 1.000 | 0.344 |
| Macro one-vs-rest ROC AUC | 1.000 | 0.495 |
| Comorbidity recall | 100.0% | 21.2% |

The reduced-feature experiment excludes brain fog level, depression PHQ-9 score, fatigue severity scale score, PEM presence and PEM duration. Their removal reduces discrimination to roughly chance-level AUC, highlighting dependence on potentially label-defining features. The reduced holdout accuracy is also below the majority-class share (40.1%). The study cannot determine whether labels were generated from these fields or independently assessed; it flags a **potential**, not confirmed, source of label leakage.

![Reduced-feature holdout confusion matrix](figures/sensitivity-confusion-matrix.svg)

[Full-feature confusion matrix](figures/confusion-matrix.svg) · [Reduced-feature precision and recall](figures/class-performance.svg) · [Aggregate numerical results and every candidate CV score](results/summary.json)

## Implementation and reproducibility

Python 3.12, NumPy and pandas. The analysis uses explicit implementations of reference-category multinomial logistic regression (Newton optimization), weighted CART, and a stratified-bootstrap random forest; probability scoring, CV splitting, confidence intervals and metrics are included in source. This makes the executed protocol auditable and distinct from the retired coursework implementation. Six synthetic regression tests verify data validation, fold-local preprocessing, stratification, model outputs and metric calculations.

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

# Place an authorized local copy of the source CSV under data/.
python -m src.clinical_analysis audit --data data/group_16.csv --output reports/data_audit.json
python -m src.clinical_analysis train --data data/group_16.csv --output-dir reports
python -m src.render_figures --summary reports/summary.json --output-dir reports/figures
```

| Repository area | Purpose |
|---|---|
| [src/clinical_analysis.py](src/clinical_analysis.py) | Audit, modeling, leakage controls, evaluation and sensitivity analysis |
| [src/render_figures.py](src/render_figures.py) | Recreate vector figures from aggregate outputs |
| [Data dictionary](docs/data_dictionary.md) | Feature definitions and integrity checks |
| [Model card](MODEL_CARD.md) | Intended use, validation gaps and responsible interpretation |
| [results/summary.json](results/summary.json) | Aggregate reproducible benchmark results |
| [tests/](tests/) | Synthetic data regression tests |

## Responsible use

Only aggregate statistics and charts are published. Raw source records, row-level predictions, source fingerprints and fitted model files are not included in the current source tree. The provenance, cohort construction, participant IDs, label ascertainment, missingness mechanism and external representativeness are not independently verified. A row-level stratified split cannot exclude participant-level, site-level or temporal dependence without appropriate identifiers. Statistical intervals are conditional on this internal holdout, not population-level evidence; the perfect-score bootstrap interval is degenerate and must not be interpreted as certainty.

**Academic research prototype only. Not a diagnostic system, clinical trial, drug-development study or validated medical device.**
