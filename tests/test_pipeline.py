import unittest

from sklearn.linear_model import LogisticRegression

from src.components.data_ingestion import load_data, split_data
from src.components.data_transformation import add_features, make_pipeline


class TestPipeline(unittest.TestCase):
    def test_split(self):
        X, test, y, labels = split_data(*load_data())
        self.assertFalse(set(X.index) & set(test.index))
        self.assertFalse({"customerID", "Churn"}.intersection(X))
        self.assertAlmostEqual(y.mean(), labels.mean(), places=2)

    def test_features(self):
        X, _ = load_data()
        small = X.iloc[:2].assign(tenure=[12, 13])
        out = add_features(small)
        self.assertEqual(out.new_customer.tolist(), [1, 0])
        self.assertTrue(out.service_count.between(0, 9).all())
        self.assertNotIn("new_customer", small)
        with self.assertRaises(ValueError):
            add_features(small.assign(Churn=1))

    def test_transform_unseen(self):
        X, y = load_data()
        model = make_pipeline(LogisticRegression(max_iter=500))
        model.fit(X.iloc[:250], y.iloc[:250])
        row = X.iloc[[300]].assign(Contract="Unseen", TotalCharges=float("nan"))
        self.assertTrue(0 <= model.predict_proba(row)[0, 1] <= 1)
        imputer = model.named_steps["preprocessor"].named_transformers_["numeric"]["impute"]
        self.assertEqual(imputer.statistics_[2], X.iloc[:250].TotalCharges.median())
