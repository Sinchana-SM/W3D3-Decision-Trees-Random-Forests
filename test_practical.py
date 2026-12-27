"""Basic tests for the W3D3 practical."""
import sys
import unittest
from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class TestW3D3Practical(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        df = pd.read_csv(ROOT / "data" / "breast_cancer.csv")
        cls.X = df.drop(columns="target")
        cls.y = df["target"]
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = train_test_split(
            cls.X, cls.y, test_size=0.2, random_state=42, stratify=cls.y
        )

    def test_dataset_has_binary_target(self):
        self.assertEqual(set(self.y.unique()), {0, 1})
        self.assertGreater(len(self.X), 100)

    def test_decision_tree_fits_and_predicts(self):
        model = DecisionTreeClassifier(max_depth=4, random_state=42)
        model.fit(self.X_train, self.y_train)
        self.assertEqual(len(model.predict(self.X_test)), len(self.y_test))

    def test_random_forest_fits_and_predicts(self):
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(self.X_train, self.y_train)
        self.assertEqual(len(model.predict(self.X_test)), len(self.y_test))


if __name__ == "__main__":
    unittest.main()
