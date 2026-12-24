"""Tests use generated dummy observations, not clinical or patient data."""
import unittest
import numpy as np
import pandas as pd

from src.clinical_analysis import (
    CLASSES, NUMERIC, CATEGORICAL, FEATURES, TARGET, audit_data,
    make_preprocessor, train,
)


def fixture(n=90):
    rng = np.random.default_rng(42)
    data = {col: rng.uniform(1, 10, n) for col in NUMERIC}
    data["age"] = np.arange(n) + 18
    data["pem_present"] = np.arange(n) % 2
    for col in CATEGORICAL:
        data[col] = ["a" if i % 2 == 0 else "b" for i in range(n)]
    data[TARGET] = [CLASSES[i % 3] for i in range(n)]
    return pd.DataFrame(data)


class IntegrityTests(unittest.TestCase):
    def test_valid_data(self):
        raw = fixture()
        raw.loc[0, "age"] = np.nan
        frame, report = audit_data(raw)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["missingness"]["age"]["count"], 1)
        self.assertEqual(report["class_counts"]["Both"], 30)
        self.assertEqual(len(frame), 90)

    def test_schema_errors(self):
        _, report = audit_data(fixture().drop(columns=["age"]))
        self.assertIn("age", report["missing_required_columns"])
        self.assertTrue(report["errors"])

    def test_invalid_and_duplicate(self):
        raw = fixture()
        raw["age"] = raw["age"].astype(object)
        raw.loc[0, "age"] = "invalid"
        raw.loc[1, TARGET] = "unknown"
        raw = pd.concat([raw, raw.iloc[[3]]], ignore_index=True)
        _, report = audit_data(raw)
        self.assertEqual(report["invalid_numeric_counts"]["age"], 1)
        self.assertEqual(report["invalid_target_count"], 1)
        self.assertEqual(report["duplicate_feature_records"], 2)
        self.assertTrue(report["errors"])

    def test_range_review(self):
        raw = fixture()
        raw.loc[0, "depression_phq9_score"] = 31
        _, report = audit_data(raw)
        self.assertEqual(report["range_review_counts"]["phq9_outside_0_27"], 1)
        self.assertTrue(report["review_flags"])

    def test_preprocessing_is_train_only(self):
        raw = fixture()
        raw.loc[0, "age"] = np.nan
        frame, _ = audit_data(raw)
        preprocessor = make_preprocessor().fit(frame.iloc[:60][FEATURES])
        numeric_imputer = preprocessor.named_transformers_["numeric"].named_steps["impute"]
        self.assertAlmostEqual(
            numeric_imputer.statistics_[NUMERIC.index("age")],
            frame.iloc[:60]["age"].median(),
        )
        before = numeric_imputer.statistics_.copy()
        preprocessor.transform(frame.iloc[60:][FEATURES])
        np.testing.assert_array_equal(before, numeric_imputer.statistics_)

    def test_full_evaluation(self):
        frame, _ = audit_data(fixture())
        result = train(frame)
        self.assertEqual(len(result["cv_comparison"]), 4)
        self.assertEqual(result["n_train"] + result["n_test"], 90)
        self.assertEqual(sum(map(sum, result["holdout"]["confusion_matrix"])),
                         result["n_test"])
        self.assertIn("mecfs_only_roc_auc", result["holdout"])
        self.assertIn("Both", result["holdout"]["per_class"])
        self.assertEqual(result["selection_metric"], "macro_f1")


if __name__ == "__main__":
    unittest.main()
