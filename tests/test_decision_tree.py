import unittest
import numpy as np

from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier


class TestDecisionTree(unittest.TestCase):

    def setUp(self):
        wine = load_wine()

        self.X = wine.data
        self.y = wine.target

        self.model = DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        )

        self.model.fit(self.X, self.y)

    def test_prediction_shape(self):
        predictions = self.model.predict(self.X[:10])

        self.assertEqual(len(predictions), 10)

    def test_valid_classes(self):
        predictions = self.model.predict(self.X[:10])

        self.assertTrue(
            set(predictions).issubset({0, 1, 2})
        )

    def test_empty_input(self):
        with self.assertRaises(ValueError):
            self.model.predict(np.empty((0, 13)))

    def test_single_prediction(self):
        predictions = self.model.predict(self.X[:1])

        self.assertEqual(len(predictions), 1)


if __name__ == "__main__":
    unittest.main()