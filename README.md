# Decision Tree Diagnostic Model Deployment Guide

## 📋 Project Overview

This project uses a Decision Tree Classifier to predict three diagnostic categories: ME/CFS, Depression, and Both. The model is optimized using GridSearchCV with a focus on ME/CFS recall to minimize missed diagnoses.

---

## 🎯 Quick Start

### Prerequisites

- Python 3.8+
- Jupyter Notebook
- Required packages: `pandas`, `numpy`, `scikit-learn`, `joblib`

Install dependencies:
```bash
pip install pandas numpy scikit-learn joblib
```

---

## 📂 Project Structure

```
project_root/
├── BIGDATA-FINAL-6.ipynb          # Main notebook (training code)
├── group_16.csv                    # Input data file
├── models/
│   ├── final_model.pkl             # Trained model
│   └── model_metadata.json         # Model metadata
├── predictions.csv                 # Inference results (output)
└── README.md                        # This file
```

---

## 🚀 Usage Steps

### [Step 1] Export Model

Create a new cell in your Jupyter Notebook and copy-paste the following code:

```python
import joblib, os, json

print("\n" + "="*80)
print("[SECTION E - Final] Export Optimized Decision Tree Model (GridSearchCV best_estimator)")
print("="*80)

# Re-run Decision Tree GridSearchCV to get the optimal model
dt_preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ],
    remainder='passthrough'
)

dt_pipeline_template = Pipeline(steps=[
    ('preprocessing', dt_preprocessor),
    ('classifier', DecisionTreeClassifier(random_state=42))
])

dt_param_grid = {
    'classifier__max_depth': [3, 5, 7],
    'classifier__min_samples_split': [15, 20],
    'classifier__criterion': ['gini'],
    'classifier__class_weight': ['balanced']
}

print("\n✓ Step 1: Re-running GridSearchCV to find optimal model...")
dt_grid_search = GridSearchCV(
    dt_pipeline_template,
    dt_param_grid,
    cv=skf,
    scoring=mecfs_scorer,
    n_jobs=-1,
    verbose=0
)

dt_grid_search.fit(X_train_val, y_train_val)
print(f"  Best parameters: {dt_grid_search.best_params_}")
print(f"  Best CV score: {dt_grid_search.best_score_:.4f}")

# Get the optimally trained pipeline
dt_best_pipeline = dt_grid_search.best_estimator_

print("\n✓ Step 2: Verifying optimal model...")
test_pred = dt_best_pipeline.predict(X_test_final[:5])
print(f"  Prediction verification successful: {test_pred}")

# Save the optimal model
os.makedirs("models", exist_ok=True)

model_path = "models/final_model.pkl"
joblib.dump(dt_best_pipeline, model_path)
file_size = os.path.getsize(model_path) / 1024
print(f"\n✓ Step 3: Saving model")
print(f"  File path: {model_path}")
print(f"  File size: {file_size:.2f} KB")

# Save metadata
metadata = {
    "model_type": "Decision Tree Classifier (Optimised)",
    "target_classes": list(le_target.classes_),
    "numeric_features": [
        "age", "sleep_quality_index", "brain_fog_level", "physical_pain_score",
        "stress_level", "depression_phq9_score", "fatigue_severity_scale_score",
        "pem_duration_hours", "hours_of_sleep_per_night", "pem_present"
    ],
    "categorical_features": [
        "gender", "work_status", "social_activity_level",
        "exercise_frequency", "meditation_or_mindfulness"
    ],
    "best_hyperparameters": dt_grid_search.best_params_,
    "best_cv_score": float(dt_grid_search.best_score_),
    "test_set_metrics": {
        "accuracy": float(dt_results["accuracy"]),
        "precision_macro": float(dt_results["precision_macro"]),
        "recall_macro": float(dt_results["recall_macro"]),
        "f1_macro": float(dt_results["f1_macro"]),
        "mecfs_recall": float(dt_results["recall_per_class"][2]),
        "depression_recall": float(dt_results["recall_per_class"][1]),
        "both_recall": float(dt_results["recall_per_class"][0])
    }
}

with open("models/model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"✓ Step 4: Saving metadata")
print(f"  File path: models/model_metadata.json")

print("\n" + "="*80)
print("✅ Model export completed! Ready for inference")
print("="*80)
```

**Expected Output**:
```
================================================================================
[SECTION E - Final] Export Optimized Decision Tree Model (GridSearchCV best_estimator)
================================================================================

✓ Step 1: Re-running GridSearchCV to find optimal model...
  Best parameters: {...}
  Best CV score: 0.8234

✓ Step 2: Verifying optimal model...
  Prediction verification successful: [0 1 2 1 2]

✓ Step 3: Saving model
  File path: models/final_model.pkl
  File size: 245.32 KB

✓ Step 4: Saving metadata
  File path: models/model_metadata.json

================================================================================
✅ Model export completed! Ready for inference
================================================================================
```

---

### [Step 2] Run Inference

Create a new cell and copy-paste the following code:

```python
import pandas as pd, joblib, warnings
warnings.filterwarnings('ignore')

print("\n" + "="*80)
print("Decision Tree Inference")
print("="*80)

INPUT_CSV = "group_16.csv"
OUTPUT_CSV = "predictions.csv"
MODEL_FILE = "models/final_model.pkl"

NUMERIC = [
    "age", "sleep_quality_index", "brain_fog_level", "physical_pain_score",
    "stress_level", "depression_phq9_score", "fatigue_severity_scale_score",
    "pem_duration_hours", "hours_of_sleep_per_night", "pem_present"
]

CATEGORICAL = [
    "gender", "work_status", "social_activity_level",
    "exercise_frequency", "meditation_or_mindfulness"
]

print(f"\n✓ Step 1: Loading data")
df = pd.read_csv(INPUT_CSV)
print(f"  Successfully loaded: {len(df)} rows × {len(df.columns)} columns")

print(f"\n✓ Step 2: Handling missing values")
df_proc = df.copy()
for col in NUMERIC:
    if df_proc[col].isnull().sum() > 0:
        df_proc[col] = df_proc[col].fillna(df_proc[col].mean())

for col in CATEGORICAL:
    if df_proc[col].isnull().sum() > 0:
        mode_val = df_proc[col].mode()
        df_proc[col] = df_proc[col].fillna(mode_val[0] if len(mode_val) > 0 else "Unknown")

print(f"\n✓ Step 3: Loading model")
model = joblib.load(MODEL_FILE)
print(f"  Model loaded successfully")

print(f"\n✓ Step 4: Running inference")
y_pred = model.predict(df_proc[NUMERIC + CATEGORICAL])
print(f"  Inference completed: {len(y_pred)} predictions")

print(f"\n✓ Step 5: Saving results")
INT_TO_LABEL = {0: "Both", 1: "Depression", 2: "ME/CFS"}
df["prediction"] = [INT_TO_LABEL[int(x)] for x in y_pred]
df.to_csv(OUTPUT_CSV, index=False)

pred_dist = pd.Series([INT_TO_LABEL[int(x)] for x in y_pred]).value_counts()
print(f"\nPrediction distribution:")
for label, count in sorted(pred_dist.items()):
    pct = 100 * count / len(y_pred)
    print(f"  {label:15}: {count:4} ({pct:5.1f}%)")

print(f"\n✅ Complete!")
print(f"   Input file: {INPUT_CSV} ({len(df)} rows)")
print(f"   Output file: {OUTPUT_CSV}")
print("="*80)
```

**Expected Output**:
```
================================================================================
Decision Tree Inference
================================================================================

✓ Step 1: Loading data
  Successfully loaded: 150 rows × 16 columns

✓ Step 2: Handling missing values

✓ Step 3: Loading model
  Model loaded successfully

✓ Step 4: Running inference
  Inference completed: 150 predictions

✓ Step 5: Saving results

Prediction distribution:
  Both           : 45 ( 30.0%)
  Depression     : 60 ( 40.0%)
  ME/CFS         : 45 ( 30.0%)

✅ Complete!
   Input file: group_16.csv (150 rows)
   Output file: predictions.csv
================================================================================
```

---

## 📊 Input Data Format

`group_16.csv` must contain the following columns:

### Numeric Features (10)
- `age`: Patient age
- `sleep_quality_index`: Sleep quality score
- `brain_fog_level`: Brain fog severity
- `physical_pain_score`: Physical pain rating
- `stress_level`: Stress level
- `depression_phq9_score`: PHQ-9 depression score
- `fatigue_severity_scale_score`: Fatigue severity rating
- `pem_duration_hours`: Post-exertional malaise duration (hours)
- `hours_of_sleep_per_night`: Average sleep hours
- `pem_present`: PEM presence (0=No, 1=Yes)

### Categorical Features (5)
- `gender`: Gender
- `work_status`: Work status
- `social_activity_level`: Social activity level
- `exercise_frequency`: Exercise frequency
- `meditation_or_mindfulness`: Meditation/mindfulness practice (Yes/No)

### Target Variable (Training only)
- `diagnosis`: Diagnostic result (ME/CFS / Depression / Both)

---

## 📈 Output Format

`predictions.csv` will contain all original columns plus the `prediction` column:

| Column Name | Type | Description |
|-------------|------|-------------|
| ... | ... | Original data columns |
| `prediction` | string | Predicted diagnosis (Both / Depression / ME/CFS) |

---

## 🔧 Model Information

### Model Architecture
- **Type**: Decision Tree Classifier
- **Optimization Method**: GridSearchCV (5-fold Stratified K-Fold)
- **Optimization Target**: ME/CFS Recall (minimize false negatives)

### Optimal Hyperparameters
- `max_depth`: 3-7 (automatically selected by GridSearchCV)
- `min_samples_split`: 15-20
- `criterion`: gini
- `class_weight`: balanced

### Performance Metrics (Test Set)
See the `test_set_metrics` section in `models/model_metadata.json`

---

## 🛠️ Troubleshooting

### Problem 1: `NotFittedError: This ColumnTransformer instance is not fitted yet`

**Cause**: Model was not saved or loaded correctly

**Solution**:
1. Ensure you completed [Step 1] export code fully
2. Verify `models/final_model.pkl` file size > 100 KB
3. Re-run [Step 1] and [Step 2]

### Problem 2: `FileNotFoundError: group_16.csv`

**Cause**: Input file not in current directory

**Solution**:
```python
# Check file location
import os
print("Current directory:", os.getcwd())
print("File exists:", os.path.exists("group_16.csv"))

# If you need to change path, modify INPUT_CSV variable
INPUT_CSV = "/path/to/group_16.csv"  # Change to actual path
```

### Problem 3: `NameError: name 'X_train_val' is not defined`

**Cause**: Main notebook not fully executed

**Solution**: 
1. Open `BIGDATA-FINAL-6.ipynb` in Jupyter
2. Click menu `Cell` → `Run All`
3. Wait for all cells to complete
4. Then run [Step 1] and [Step 2]

---

## 📝 Class Mapping

| Value | Diagnosis | Description |
|-------|-----------|-------------|
| 0 | Both | Both ME/CFS and Depression |
| 1 | Depression | Depression only |
| 2 | ME/CFS | ME/CFS only |

---

## 💡 Important Notes

1. **Missing Value Handling**:
   - Numeric features: filled with column mean
   - Categorical features: filled with mode

2. **Preprocessing Steps**:
   - Categorical features: OneHotEncoder
   - Numeric features: kept as-is (Decision Tree doesn't require scaling)

3. **Performance Priority**:
   - First: Maximize ME/CFS Recall (minimize false negatives)
   - Second: Overall accuracy and macro-averaged metrics

---

## 📞 Support

If you encounter issues, verify:
1. ✅ Main notebook has been fully executed
2. ✅ Input data format is correct
3. ✅ All required packages are installed
4. ✅ File paths are correct

---

## 📄 Version Information

- Created: 2025-12-03
- Python Version: 3.8+
- scikit-learn Version: 0.24+
- Model Type: Decision Tree Classifier (GridSearchCV Optimised)

---

**Happy using!** 🚀