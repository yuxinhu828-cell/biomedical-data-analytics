# Model card — symptom-pattern classification

## Scope and intended use

Exploratory academic classification of three existing labels: ME/CFS, Depression and Both. The unit of observation and provenance of the source dataset are not independently established by the repository. Neither the archived classifier nor the revised pipeline is intended to diagnose, screen, triage, recommend treatment, or make patient-level decisions. The project is not an HIV or drug-development study.

## Archived model

- Optimized decision tree; `class_weight=balanced`, `criterion=gini`, `max_depth=3`, `min_samples_split=15`.
- Historical 80/20 stratified split and five-fold stratified cross-validation, seed 42.
- Historical optimization target: ME/CFS-only recall.
- Reported metrics: see [model_metadata.json](model_metadata.json); comorbidity recall was 0.5309.
- Historical notebook retains exploratory analysis, including missingness, class distribution and correlations.

## Revised protocol

- Require a labeled, authorized CSV; use only documented features.
- Audit schema, missingness, label support and duplicates, and record a SHA-256 fingerprint.
- Stop for invalid inputs or duplicate feature vectors rather than silently delete records. Identical features may be legitimate; review their provenance before splitting. Distinct rows may still share a participant; participant-level or temporal grouping is necessary if repeated measures exist.
- Reserve the holdout before fitting preprocessing, and fit pipelines separately within CV folds.
- Compare candidate families by CV macro F1; assess only the selected model on the holdout.
- Report class support, class-level recall, false-negative counts, confusion matrix and score-based ROC AUC. Treat Both as its own class; separately evaluate recall across labels containing ME/CFS.
- Record settings, package versions and selected parameters. No model artifact or record-level output is exported by default.

## Limitations and responsible interpretation

The archived experiment imputes missing values across the full dataset before splitting, potentially biasing results. Some archived ROC comparisons use hard class predictions instead of continuous scores. The corrected protocol is not yet rerun on the unavailable original CSV. Original scores must not be interpreted as a validated clinical benchmark.

Label origin and reliability, sampling, participant identity, site/time effects, missingness mechanisms, and demographic representativeness require further investigation. Symptom scores may overlap with the construction of diagnostic labels; this could cause target leakage even with correctly isolated preprocessing. Low recall for the Both class highlights the risk of overlooking comorbidity. Performance by subgroup, calibration, uncertainty intervals, external or prospective validation and intended-use safety assessment remain necessary before clinical research conclusions. No cost or clinical benefit is established.

## Data governance

Use only access-authorized datasets under applicable policies and agreements. Inspect the legacy notebook and spreadsheet for sensitive content, authorization and redistribution rights before sharing externally. Do not commit raw records, identifiers, local model artifacts or row-level outputs. Aggregate results can also reveal small groups; review reports before sharing. The synthetic unit tests contain no real medical data.
