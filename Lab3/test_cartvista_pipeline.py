import shlex
import subprocess
import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from airflow.dag_processing.dagbag import DagBag


class WeeklyScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project = Path(__file__).resolve().parent / "cartvista-mlops"
        bag = DagBag(dag_folder=str(project / "airflow_home/dags/cartvista_pipeline.py"))
        if bag.import_errors:
            raise AssertionError(bag.import_errors)
        cls.project = project
        cls.dag = bag.dags["cartvista_weekly_retrain"]
        cls.task = cls.dag.get_task("score_weekly")

    def test_scoring_requires_successful_promotion(self):
        self.assertEqual(self.task.upstream_task_ids, {"promote"})
        self.assertEqual(self.task.trigger_rule, "all_success")
        self.assertEqual(self.dag.get_task("promote").downstream_task_ids, {"score_weekly"})
        self.assertEqual(self.task.downstream_task_ids, set())

    def test_export_precedes_container_and_mounts_fresh_champion(self):
        commands = Mock(return_value="")
        with patch.dict(self.task.python_callable.__globals__, {"run": commands}):
            output = self.task.python_callable()

        calls = [shlex.split(call.args[0]) for call in commands.call_args_list]
        self.assertEqual(calls, [
            [sys.executable, "export_champion.py"],
            [
                "docker", "run", "--rm",
                "-v", f"{self.project}:/data",
                "-v", f"{self.project / 'model_export'}:/app/model_export:ro",
                "cartvista-scorer:v1",
                "/data/churn_data.csv", "/data/scored.csv",
            ],
        ])
        self.assertEqual(output, str(self.project / "scored.csv"))

    def test_export_failure_prevents_stale_model_scoring(self):
        error = subprocess.CalledProcessError(1, "export_champion.py")
        commands = Mock(side_effect=error)
        with patch.dict(self.task.python_callable.__globals__, {"run": commands}):
            with self.assertRaises(subprocess.CalledProcessError):
                self.task.python_callable()
        commands.assert_called_once()
        self.assertEqual(
            shlex.split(commands.call_args.args[0]),
            [sys.executable, "export_champion.py"],
        )

    def test_container_failure_is_not_reported_as_success(self):
        error = subprocess.CalledProcessError(1, "docker run")
        commands = Mock(side_effect=["", error])
        with patch.dict(self.task.python_callable.__globals__, {"run": commands}):
            with self.assertRaises(subprocess.CalledProcessError):
                self.task.python_callable()
        self.assertEqual(commands.call_count, 2)

    def test_impossible_gate_callback_appends_timestamp_and_failing_auc(self):
        task = self.dag.get_task("validate_best")
        client = Mock()
        client.get_experiment_by_name.return_value.experiment_id = "1"
        client.search_runs.return_value = [
            SimpleNamespace(data=SimpleNamespace(metrics={"test_auc": 0.83}))
        ]
        with TemporaryDirectory() as folder:
            overrides = {
                "PROJECT": Path(folder),
                "get_current_context": lambda: {"params": {"auc_gate": 1.01}},
            }
            with patch.dict(task.python_callable.__globals__, overrides), \
                    patch("mlflow.set_tracking_uri"), \
                    patch("mlflow.MlflowClient", return_value=client):
                with self.assertRaises(ValueError) as failure:
                    task.python_callable()
                for run_id in ("first_failure", "second_failure"):
                    for callback in task.on_failure_callback:
                        callback({
                            "run_id": run_id,
                            "exception": failure.exception,
                        })

            lines = (Path(folder) / "gate_failures.log").read_text().splitlines()
            self.assertEqual(len(lines), 2)
            for line, run_id in zip(lines, ("first_failure", "second_failure")):
                timestamp = datetime.fromisoformat(line.split(" ", 1)[0])
                self.assertEqual(timestamp.utcoffset(), timedelta(0))
                self.assertIn(f"run_id={run_id}", line)
                self.assertIn("AUC=0.8300", line)
                self.assertIn("gate=1.01", line)

    def test_normal_gate_still_accepts_passing_auc(self):
        task = self.dag.get_task("validate_best")
        client = Mock()
        client.get_experiment_by_name.return_value.experiment_id = "1"
        client.search_runs.return_value = [
            SimpleNamespace(data=SimpleNamespace(metrics={"test_auc": 0.83}))
        ]
        overrides = {
            "get_current_context": lambda: {"params": self.dag.params},
        }
        with patch.dict(task.python_callable.__globals__, overrides), \
                patch("mlflow.set_tracking_uri"), \
                patch("mlflow.MlflowClient", return_value=client):
            self.assertEqual(task.python_callable(), 0.83)


if __name__ == "__main__":
    unittest.main()
