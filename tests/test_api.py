import unittest

from fastapi.testclient import TestClient
from test_predictor import PASSENGER

from web.app import app


class ApiTests(unittest.TestCase):
    def test_health_and_ui(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json()["status"], "ok")
            self.assertIn("Titanic Survival Predictor", client.get("/").text)
            self.assertIn("test_metrics", client.get("/model-info").json())

    def test_single_and_batch_prediction_match(self):
        with TestClient(app) as client:
            single = client.post("/predict", json=PASSENGER)
            batch = client.post("/predict/batch", json=[PASSENGER, PASSENGER])
            self.assertEqual(single.status_code, 200)
            self.assertEqual(batch.status_code, 200)
            self.assertEqual(batch.json(), [single.json(), single.json()])

    def test_invalid_input(self):
        with TestClient(app) as client:
            response = client.post("/predict", json=dict(PASSENGER, age=-10))
            self.assertEqual(response.status_code, 422)
            self.assertEqual(client.post("/predict/batch", json=[]).status_code, 422)
            too_many = [PASSENGER] * 101
            self.assertEqual(client.post("/predict/batch", json=too_many).status_code, 422)


if __name__ == "__main__":
    unittest.main()
