"""Synthetic tests: no health records enter the test suite."""
import unittest
import numpy as np
import pandas as pd
from src.clinical_analysis import (
    CLASSES, NUMERIC, CATEGORICAL, TARGET, FEATURES, audit, Preprocessor,
    Logistic, Tree, Forest, Majority, stratified_holdout, stratified_folds,
    classification_metrics, probability_auc, bootstrap_ci, build, candidates,
    wilson_accuracy_interval
)


def fixture():
    n = 90
    rng = np.random.default_rng(7)
    labels = np.arange(n) % 3
    data = {name: rng.normal(4, .1, n) + 2*labels for name in NUMERIC}
    data["age"] = 18+np.arange(n)
    data["pem_present"] = (np.arange(n)%2).astype(float)
    data["depression_phq9_score"] = np.clip(data["depression_phq9_score"],0,27)
    data.update({name: np.array(["category_a", "category_b", "category_c"])[labels]
                 for name in CATEGORICAL})
    data[TARGET] = np.array(CLASSES)[labels]
    f = pd.DataFrame(data)
    f.loc[0,"sleep_quality_index"] = np.nan
    return f


class PipelineTests(unittest.TestCase):
    def test_audit(self):
        data, a = audit(fixture())
        self.assertEqual(a["errors"], [])
        self.assertEqual(a["n_rows"],90)
        self.assertEqual(a["missing_predictor_cells"],1)
        self.assertEqual(a["duplicate_feature_records"],0)
        self.assertEqual(len(data.columns),16)

    def test_duplicate_and_invalid(self):
        f = fixture()
        f["age"] = f["age"].astype(object)
        f.loc[1,"age"] = "not-a-number"
        f = pd.concat([f,f.iloc[[2]]],ignore_index=True)
        _,a = audit(f)
        self.assertEqual(a["invalid_numeric_counts"]["age"],1)
        self.assertEqual(a["duplicate_feature_records"],2)
        self.assertTrue(a["errors"])

    def test_splits(self):
        y = np.arange(90)%3
        tr,te = stratified_holdout(y)
        self.assertEqual(len(te),18)
        self.assertEqual(len(set(tr)&set(te)),0)
        self.assertEqual(np.bincount(y[te]).tolist(),[6,6,6])
        np.testing.assert_array_equal(te,stratified_holdout(y)[1])
        seen = []
        for t,v in stratified_folds(y[tr]):
            self.assertFalse(set(t)&set(v))
            self.assertEqual(len(np.unique(y[tr][v])),3)
            seen.extend(v)
        self.assertEqual(sorted(seen),list(range(len(tr))))

    def test_preprocessing_is_fold_local(self):
        a = fixture().iloc[:60].copy()
        b = fixture().iloc[60:].copy()
        b.loc[:,"age"] = 10000
        b.loc[:,"gender"] = "unseen"
        pp=Preprocessor().fit(a)
        self.assertAlmostEqual(pp.median[NUMERIC.index("age")],a.age.median())
        x=pp.transform(b)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x.shape[1],pp.transform(a).shape[1])
        self.assertNotIn("unseen",pp.categories["gender"])
        self.assertGreater(x[:,NUMERIC.index("age")].mean(),100)
        reduced=Preprocessor(excluded=("pem_present","brain_fog_level")).fit(a)
        self.assertNotIn("pem_present",reduced.original_feature_names())
        self.assertNotIn("brain_fog_level",reduced.original_feature_names())
        self.assertEqual(reduced.transform(a).shape[1],pp.transform(a).shape[1]-2)

    def test_models(self):
        data,_=audit(fixture())
        y=np.array([CLASSES.index(s) for s in data[TARGET]])
        tr,te=stratified_holdout(y)
        pp=Preprocessor().fit(data.iloc[tr])
        xtr,xte=pp.transform(data.iloc[tr]),pp.transform(data.iloc[te])
        for model in (Logistic(.02,True),Tree(3,3,False),Forest(4,3,False,42,n_trees=8),Majority()):
            prob=model.fit(xtr,y[tr]).predict_proba(xte)
            self.assertEqual(prob.shape,(len(te),3))
            self.assertTrue(np.isfinite(prob).all())
            np.testing.assert_allclose(prob.sum(axis=1),1)
            if not isinstance(model,Majority):
                self.assertGreater(classification_metrics(y[te],prob.argmax(axis=1))["macro_f1"],.9)

    def test_confusion_and_auc(self):
        y=np.array([0,0,1,1,2,2])
        p=np.array([0,1,1,1,2,0])
        m=classification_metrics(y,p)
        self.assertAlmostEqual(m["accuracy"],4/6)
        self.assertEqual(m["confusion_matrix"],[[1,1,0],[0,2,0],[1,0,1]])
        self.assertEqual(m["by_class"]["Both"]["false_negatives"],1)
        self.assertEqual(probability_auc(np.array([True,True,False,False]),
                                         np.array([.9,.8,.2,.1])),1.)
        self.assertEqual(probability_auc(np.array([True,False]),np.array([.5,.5])),.5)
        ci=bootstrap_ci(y,p,n=100)
        self.assertEqual(ci,bootstrap_ci(y,p,n=100))
        interval=wilson_accuracy_interval(np.arange(162),np.arange(162))
        self.assertAlmostEqual(interval[0],.976836559,places=7)
        self.assertAlmostEqual(interval[1],1.)


if __name__ == "__main__":
    unittest.main()


