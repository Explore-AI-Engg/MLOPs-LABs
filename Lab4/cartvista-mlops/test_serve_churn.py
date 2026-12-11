import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient
from mlflow.exceptions import MlflowException

import serve_churn


CUSTOMER = {
    "tenure_months": 24,
    "monthly_spend": 1500.0,
    "orders_per_month": 3,
    "support_tickets": 1,
    "uses_discounts": 1,
    "app_sessions": 10,
}


class ModelStartupTests(unittest.TestCase):
    def setUp(self):
        state = patch.dict(serve_churn.state, {}, clear=True)
        state.start()
        self.addCleanup(state.stop)

    def test_exported_startup_loads_packaged_model_without_registry(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = {
                "model": "cartvista-churn",
                "alias": "champion",
                "version": 6,
                "run_id": "exported-run",
            }
            (Path(directory) / "registry_metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            with (
                patch.object(serve_churn, "MODEL_EXPORT_DIR", directory),
                patch.object(serve_churn.mlflow.sklearn, "load_model") as loader,
                patch.object(serve_churn, "MlflowClient") as registry,
            ):
                serve_churn.load_model()

            loader.assert_called_once_with(directory)
            registry.assert_not_called()
            self.assertIs(serve_churn.state["model"], loader.return_value)
            self.assertEqual(serve_churn.model_info(), metadata)

    def test_export_missing_metadata_degrades_without_registry_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(serve_churn, "MODEL_EXPORT_DIR", directory),
                patch.object(serve_churn.mlflow.sklearn, "load_model") as loader,
                patch.object(serve_churn, "MlflowClient") as registry,
            ):
                with self.assertLogs("serve_churn", level="ERROR"):
                    with TestClient(serve_churn.app) as client:
                        self.assertEqual(
                            client.get("/health").json(),
                            {"status": "degraded", "model_loaded": False},
                        )

            loader.assert_not_called()
            registry.assert_not_called()
            self.assertNotIn("model", serve_churn.state)

    def test_default_startup_preserves_registry_loading(self):
        with (
            patch.object(serve_churn, "MODEL_EXPORT_DIR", None),
            patch.object(serve_churn, "REGISTRY_DB") as database,
            patch.object(serve_churn.mlflow, "set_tracking_uri"),
            patch.object(serve_churn.mlflow.sklearn, "load_model") as loader,
            patch.object(serve_churn, "MlflowClient") as registry,
        ):
            database.is_file.return_value = True
            version = registry.return_value.get_model_version_by_alias.return_value
            version.version, version.run_id = 7, "registry-run"
            serve_churn.load_model()

        loader.assert_called_once_with("models:/cartvista-churn@champion")
        self.assertEqual(serve_churn.model_info()["version"], 7)
        self.assertEqual(serve_churn.model_info()["run_id"], "registry-run")

    def test_registry_load_failure_keeps_api_up_with_503_responses(self):
        serve_churn.state.update(
            {"model": Mock(), "version": 5, "run_id": "previous-run"}
        )
        with (
            patch.object(serve_churn, "MODEL_EXPORT_DIR", None),
            patch.object(serve_churn, "REGISTRY_DB") as database,
            patch.object(serve_churn.mlflow, "set_tracking_uri"),
            patch.object(
                serve_churn.mlflow.sklearn,
                "load_model",
                side_effect=MlflowException("Registry unavailable"),
            ),
            self.assertLogs("serve_churn", level="ERROR") as logs,
        ):
            database.is_file.return_value = True
            with TestClient(serve_churn.app) as client:
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(
                    health.json(), {"status": "degraded", "model_loaded": False}
                )
                requests = [
                    ("POST", "/predict", CUSTOMER),
                    ("POST", "/predict-batch", {"customers": [CUSTOMER]}),
                    ("GET", "/model-info", None),
                ]
                for method, path, payload in requests:
                    with self.subTest(path=path):
                        response = client.request(method, path, json=payload)
                        self.assertEqual(response.status_code, 503)
                        self.assertEqual(response.json(), {"detail": "Model unavailable"})

        self.assertIn("Registry unavailable", "\n".join(logs.output))
        self.assertEqual(serve_churn.state, {})

    def test_metadata_lookup_failure_does_not_publish_partial_model(self):
        with (
            patch.object(serve_churn, "MODEL_EXPORT_DIR", None),
            patch.object(serve_churn, "REGISTRY_DB") as database,
            patch.object(serve_churn.mlflow, "set_tracking_uri"),
            patch.object(serve_churn.mlflow.sklearn, "load_model"),
            patch.object(serve_churn, "MlflowClient") as registry,
            self.assertLogs("serve_churn", level="ERROR"),
        ):
            database.is_file.return_value = True
            registry.return_value.get_model_version_by_alias.side_effect = (
                MlflowException("Alias unavailable")
            )
            serve_churn.load_model()

        self.assertEqual(serve_churn.state, {})
        self.assertEqual(
            serve_churn.health(), {"status": "degraded", "model_loaded": False}
        )

    def test_missing_registry_does_not_create_an_empty_database(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "mlflow.db"
            with (
                patch.object(serve_churn, "MODEL_EXPORT_DIR", None),
                patch.object(serve_churn, "REGISTRY_DB", database),
                patch.object(serve_churn.mlflow.sklearn, "load_model") as loader,
                patch.object(serve_churn, "MlflowClient") as registry,
                self.assertLogs("serve_churn", level="ERROR"),
            ):
                serve_churn.load_model()

            self.assertFalse(database.exists())
            loader.assert_not_called()
            registry.assert_not_called()
            self.assertEqual(
                serve_churn.health(), {"status": "degraded", "model_loaded": False}
            )


class ChurnProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.classes_ = np.array([0, 1])
        self.model.predict.return_value = np.array([1])
        self.model.predict_proba.return_value = np.array([[0.27, 0.73]])
        state = patch.dict(
            serve_churn.state,
            {"model": self.model, "version": 7, "run_id": "test-run"},
            clear=True,
        )
        state.start()
        self.addCleanup(state.stop)
        self.client = TestClient(serve_churn.app)
        self.addCleanup(self.client.close)

    def test_predict_adds_probability_and_preserves_existing_fields(self):
        response = self.client.post("/predict", json=CUSTOMER)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["churn_prediction"], 1)
        self.assertEqual(data["churn_probability"], 0.73)
        self.assertEqual(data["model_version"], 7)
        self.assertGreaterEqual(data["inference_ms"], 0)
        frame = self.model.predict_proba.call_args.args[0]
        self.assertEqual(frame.to_dict(orient="records"), [CUSTOMER])

    def test_probability_uses_churn_class_not_a_fixed_column(self):
        self.model.classes_ = np.array([1, 0])
        self.model.predict_proba.return_value = np.array([[0.83, 0.17]])

        response = self.client.post("/predict", json=CUSTOMER)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["churn_probability"], 0.83)

    def test_native_model_preserves_batch_response(self):
        self.model.predict.return_value = np.array([1, 0])

        response = self.client.post(
            "/predict-batch", json={"customers": [CUSTOMER, CUSTOMER]}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"predictions": [1, 0], "count": 2, "model_version": 7},
        )
        self.model.predict_proba.assert_not_called()


if __name__ == "__main__":
    unittest.main()
