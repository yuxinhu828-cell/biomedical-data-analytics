# Clinical data integrity & symptom-pattern classification

**Academic research prototype | Biomedical data analytics | Reproducible machine learning**

A three-class classification study of symptom-related data labeled **ME/CFS**, **Depression**, or **Both**. The central question is whether structured symptom and demographic features can distinguish these recorded categories, particularly when symptoms overlap. This is an exploratory coursework project—not a diagnostic system, clinical trial, or validated medical device.

## Research objectives

- Assess input completeness, structural validity, class distribution and duplicate records before modeling.
- Build reproducible preprocessing and classification pipelines using 15 features and four classical ML model families.
- Evaluate class-specific performance, false negatives and the difficulty of distinguishing comorbidity rather than relying on overall accuracy alone.

## Historical experiment — archived results

The original decision-tree model reported the following metrics in [model_metadata.json](model_metadata.json).

| Metric | Archived value |
|---|---:|
| ME/CFS-only recall (5-fold CV) | 89.8% |
| Test accuracy | 80.2% |
| Test macro F1 | 78.0% |
| Test macro recall | 77.2% |
| ME/CFS-only test recall | 90.8% |
| Depression-only test recall | 87.6% |
| Both (comorbidity) test recall | 53.1% |

**Interpretation:** The lower comorbidity recall is a key limitation worth investigating. However, the original notebook filled missing values before the train/test split, creating potential preprocessing leakage; its hard-label ROC comparisons are also not reliable substitutes for score-based ROC. These are archived coursework results, not independently validated estimates or results from the revised pipeline. No new performance claims are made.

## Revised analysis workflow

1. **Data integrity:** validate required columns, numeric types, missing values, target labels, duplication and potential range anomalies; save an aggregate JSON audit.
2. **Feature engineering:** numeric imputation/scaling and categorical imputation/one-hot encoding are fitted inside each training fold.
3. **Model development:** stratified 80/20 holdout, 5-fold stratified cross-validation and training-only model selection across logistic regression, decision tree, SVM and random forest.
4. **Evaluation:** accuracy, macro precision/recall/F1, class-level metrics, confusion matrix, false negatives, recall for ME/CFS-containing labels and probability-based one-vs-rest ROC AUC.
5. **Reproducibility:** fixed seeds, dependency versions, input fingerprint and automated tests using synthetic fixtures.

The revised workflow selects by mean cross-validated macro F1 to balance performance across all three classes; this differs from the archived ME/CFS-only recall objective.

## Run the revised workflow

Python 3.11 recommended. Supply your own authorized copy of the original labeled CSV, with the schema in [the data dictionary](docs/data_dictionary.md). The original notebook references `group_16.csv`, which is not included in this repository. The archived spreadsheet has not been verified as a substitute for that training dataset.

```bash
python -m venv .venv
# Activate your environment, then:
python -m pip install -r requirements.txt

python -m src.clinical_analysis audit --data data/group_16.csv --output reports/data_audit.json
python -m src.clinical_analysis train --data data/group_16.csv --output-dir reports
python -m unittest discover -s tests -v
```

Reports are written locally and excluded from Git. Training is blocked for unresolved structural errors or duplicate feature vectors, which require provenance review. The code does not upload data or write row-level predictions. The synthetic tests exercise software behavior only; their metrics are not research findings.

## Repository guide

| File | Purpose |
|---|---|
| [src/clinical_analysis.py](src/clinical_analysis.py) | Data audit, leakage-controlled preprocessing, model selection and evaluation |
| [docs/data_dictionary.md](docs/data_dictionary.md) | Expected inputs and data-quality checks |
| [MODEL_CARD.md](MODEL_CARD.md) | Intended use, historical evidence, risks and validation gaps |
| [tests/test_clinical_analysis.py](tests/test_clinical_analysis.py) | Synthetic validation and regression tests |
| [BIGDATA FINAL .ipynb](BIGDATA%20FINAL%20.ipynb) | Original coursework and exploratory analysis |
| [model_metadata.json](model_metadata.json) | Original model configuration and results |
| [predict.ipynb](predict.ipynb) | Archived prediction example—not clinical guidance |

The original notebook, model and sample are retained for historical reference only. Do not load untrusted serialized models. Dataset provenance, permissions, label definitions, collection timing and population coverage must be established before any reuse or publication. No patient-level data are added in this revision. See the [model card](MODEL_CARD.md) for limitations.
