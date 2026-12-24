# Model card — symptom-pattern classification

## Scope and intended use

Exploratory academic classification of three existing labels: ME/CFS, Depression and Both. The unit of observation and provenance of the source dataset are not independently established by the repository. The current pipeline is not intended to diagnose, screen, triage, recommend treatment, or make patient-level decisions. The project is not an HIV or drug-development study.

## Evaluation protocol

- Require a labeled, authorized CSV; use only documented features.
- Audit schema, missingness, label support and duplicates, and record a SHA-256 fingerprint.
- Stop for invalid inputs or duplicate feature vectors rather than silently delete records. Identical features may be legitimate; review their provenance before splitting. Distinct rows may still share a participant; participant-level or temporal grouping is necessary if repeated measures exist.
- Reserve the holdout before fitting preprocessing, and fit pipelines separately within CV folds.
- Compare candidate families by CV macro F1; assess only the selected model on the holdout.
- Report class support, class-level recall, false-negative counts, confusion matrix and score-based ROC AUC. Treat Both as its own class; separately evaluate recall across labels containing ME/CFS.
- Record settings, package versions and selected parameters. No model artifact or record-level output is exported by default.

## Limitations and responsible interpretation

The earlier coursework version used preprocessing before splitting and some hard-label ROC comparisons. Those artifacts and historical performance claims have been retired from the current source tree. The current protocol addresses these issues but has not yet been evaluated on the authorized original CSV. The synthetic tests establish software behavior only.

Label origin and reliability, sampling, participant identity, site/time effects, missingness mechanisms, and demographic representativeness require further investigation. Symptom scores may overlap with the construction of diagnostic labels; this could cause target leakage even with correctly isolated preprocessing. The Both class must be evaluated independently to identify the risk of overlooking comorbidity. Performance by subgroup, calibration, uncertainty intervals, external or prospective validation and intended-use safety assessment remain necessary before clinical research conclusions. No cost or clinical benefit is established.

## Data governance

Use only access-authorized datasets under applicable policies and agreements. Verify data authorization, provenance and redistribution rights before sharing externally. The current source tree excludes the legacy spreadsheet and model artifacts; removing files from the current tree does not erase earlier repository history. Do not commit raw records, identifiers, local model artifacts or row-level outputs. Aggregate results can also reveal small groups; review reports before sharing. The synthetic unit tests contain no real medical data.
