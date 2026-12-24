# Model card — Biomedical symptom-pattern classification

## Intended use and scope

Exploratory academic analysis of three recorded categories (Both, Depression, ME/CFS) using a privately supplied coursework CSV of 810 observations and 15 predictors. Not intended for diagnosis, triage, screening, treatment selection, healthcare delivery, clinical trial decision-making or patient-level deployment. The unit of observation, dataset provenance and label-ascertainment process have not been independently established.

## Input validation

Data audit: required CSV schema, numeric conversion and finite values, exact feature/full-record duplication, label support, predictor missingness and defined range checks. 321 predictor cells were missing across 12 fields; no exact duplicate feature records, unsupported/missing outcome labels, invalid numeric values or range flags were found. Passing these checks is not equivalent to validating medical data or source lineage.

## Executed methodology

- Seed 42, stratified observation-level 80/20 split: 648 development and 162 holdout observations.
- Five-fold stratified CV, 23 model/hyperparameter configurations. Mean macro F1 is the selection criterion.
- Imputation (numeric medians), numeric scaling and categorical encodings fitted separately in each training fold. Missing and unseen categorical levels are explicit. The holdout is not used for fitting or hyperparameter selection.
- NumPy implementations of reference-category multinomial logistic regression (Newton optimization with line search), weighted CART and random forest using stratified bootstrap samples and random feature subsets. Majority class baseline. No scikit-learn results are claimed for this run.
- Full-feature winner: depth-3 decision tree, minimum leaf 8, unweighted, chosen by CV macro F1 0.9905. Decision tree and forest tied; deterministic candidate order favors the simpler tree. Only the selected model is evaluated on the holdout.
- Score-based ROC AUC uses the predicted probabilities rather than hard labels. Report class-level metrics, false negatives, macro metrics, and confusion matrices. Wilson score interval for holdout accuracy and 2,000 stratified bootstrap replicates for accuracy/macro F1. The bootstrap interval degenerates at observed perfect performance; neither interval accounts for repeated participants or cohort selection.

## Results and leakage investigation

The full-feature holdout has accuracy and macro F1 of 1.000; the chosen tree's splits use brain fog level, PHQ-9 score and PEM presence. These features may overlap with label definition. The unusually high score is a warning, not a claim of validated diagnostic prediction.

A post-hoc exploratory sensitivity experiment excludes five symptom-related fields (brain fog level, PHQ-9, fatigue severity, PEM presence and PEM duration). It repeats training-only five-fold selection on the same development split, then assesses the same holdout. Its selected balanced depth-8 random forest with minimum leaf 6 has accuracy 0.370, macro F1 0.345, macro ROC AUC 0.495, and comorbidity recall 0.212. This indicates strong feature dependence. Because the ablation was designed after the initial result and reuses the holdout, it cannot be considered a new confirmatory evaluation; independent prospective or external data are required. The label-generation procedure is unknown, so label leakage is suspected, not proven.

## Limitations

- Unknown sample collection, source permissions, participant independence, site and time effects, and label construction.
- Predictor/label overlap or synthetic rules could dominate classification. Correct fold-local preprocessing does not fix feature-level target leakage.
- No external, prospective or subgroup validation; no calibration assessment, clinical utility study, causal inference or safety validation.
- Observed internal discrimination, especially perfect performance, cannot be generalized to patients or treatment decisions.
- The dataset is small, the labels imbalanced, and the reduced-feature result is weak. Comorbidity errors deserve further investigation.
- The published figures and JSON contain only aggregate statistics. No patient-level records, scores, thresholds, fitted models or raw data are exported to the public source tree.

## Reproduction

See [README](README.md) for the exact analysis commands. Python, NumPy and pandas versions and the complete CV search results are recorded in [summary.json](results/summary.json). The six automated synthetic tests exercise the implementation but do not validate the underlying clinical labels or clinical performance.

