# Clinical data integrity & symptom-pattern classification

**Academic research prototype | Biomedical data analytics | Reproducible machine learning**

A three-class classification study of symptom-related data labeled **ME/CFS**, **Depression**, or **Both**. The central question is whether structured symptom and demographic features can distinguish these recorded categories, particularly when symptoms overlap. This is an exploratory coursework project—not a diagnostic system, clinical trial, or validated medical device.

## Research objectives

- Assess input completeness, structural validity, class distribution and duplicate records before modeling.
- Build reproducible preprocessing and classification pipelines using 15 features and four classical ML model families.
- Evaluate class-specific performance, false negatives and the difficulty of distinguishing comorbidity rather than relying on overall accuracy alone.

## Analysis workflow

1. **Data integrity:** validate required columns, numeric types, missing values, target labels, duplication and potential range anomalies; save an aggregate JSON audit.
2. **Feature engineering:** numeric imputation/scaling and categorical imputation/one-hot encoding are fitted inside each training fold.
3. **Model development:** stratified 80/20 holdout, 5-fold stratified cross-validation and training-only model selection across logistic regression, decision tree, SVM and random forest.
4. **Evaluation:** accuracy, macro precision/recall/F1, class-level metrics, confusion matrix, false negatives, recall for ME/CFS-containing labels and probability-based one-vs-rest ROC AUC.
5. **Reproducibility:** fixed seeds, dependency versions, input fingerprint and automated tests using synthetic fixtures.

Model selection uses mean cross-validated macro F1 to balance performance across all three classes. The final holdout remains separate from model selection. This workflow has not yet been evaluated on the authorized original dataset; no performance or clinical effectiveness claims are made.

## Reproduce the analysis

Python 3.11 recommended. Supply your own authorized copy of the original labeled CSV, with the schema in [the data dictionary](docs/data_dictionary.md). The expected input is `group_16.csv`. Health-related source records are not distributed with the project. Use a privately held, access-authorized copy of the original data, not an already-imputed spreadsheet.

```bash
python -m venv .venv
# Activate your environment, then:
python -m pip install -r requirements.txt

python -m src.clinical_analysis audit --data data/group_16.csv --output reports/data_audit.json
python -m src.clinical_analysis train --data data/group_16.csv --output-dir reports
python -m unittest discover -s tests -v
```

Reports are written locally and excluded from Git. Training is blocked for unresolved structural errors or duplicate feature vectors, which require provenance review. The code does not upload data or write row-level predictions. The synthetic tests exercise software behavior only; their metrics are not research findings. GitHub Actions runs the test suite without access to source records.

## Repository guide

| File | Purpose |
|---|---|
| [src/clinical_analysis.py](src/clinical_analysis.py) | Data audit, leakage-controlled preprocessing, model selection and evaluation |
| [docs/data_dictionary.md](docs/data_dictionary.md) | Expected inputs and data-quality checks |
| [MODEL_CARD.md](MODEL_CARD.md) | Intended use, risks and validation gaps |
| [tests/test_clinical_analysis.py](tests/test_clinical_analysis.py) | Synthetic validation and regression tests |
### Data governance and validation status

The current source tree excludes legacy notebooks, serialized model artifacts, historical performance tables, and sample records. Earlier versions are retained in Git history but are not part of the current analysis. Dataset provenance, permissions, label definitions, collection timing and population coverage must be established before any reuse or publication. See the [model card](MODEL_CARD.md) for limitations.
