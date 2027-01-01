import unittest
import warnings

from titanic_predictor import Predictor

PASSENGER = {
    "pclass": 1, "sex": "female", "age": 29, "sibsp": 0,
    "parch": 0, "fare": 80, "embarked": "S",
}


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = Predictor()

    def test_prediction(self):
        result = self.predictor.predict([PASSENGER])[0]
        self.assertIn(result["survived"], (0, 1))
        self.assertTrue(0 <= result["survival_probability"] <= 1)

    def test_batch_and_missing_values(self):
        missing = dict(PASSENGER, age=None, fare=None, embarked=None)
        results = self.predictor.predict([PASSENGER, missing])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0], self.predictor.predict([PASSENGER])[0])
        self.assertEqual(results[1], self.predictor.predict([missing])[0])

    def test_missing_field_rejected(self):
        with self.assertRaises(ValueError):
            self.predictor.predict([{"age": 32}])

    def test_artifact_metadata(self):
        self.assertEqual(self.predictor.metadata["dataset"], "OpenML Titanic (40945)")
        metadata = self.predictor.metadata
        self.assertEqual(metadata["training_rows"] + metadata["test_rows"], 1309)

    def test_no_version_warning_with_pinned_sklearn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            Predictor()


if __name__ == "__main__":
    unittest.main()
