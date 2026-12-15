"""Optional MLflow experiment tracker that gracefully no-ops if mlflow is absent."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)


class OptionalMLflowTracker:
    """Thin wrapper around mlflow with safe no-op fallback."""

    def __init__(self, experiment_name: str = "TurbineGuard") -> None:
        self.experiment_name = experiment_name
        try:
            import mlflow  # type: ignore[import-not-found]

            self._mlflow: Any = mlflow
            self.enabled = True
        except ImportError:
            self._mlflow = None
            self.enabled = False
            logger.info("mlflow not installed; experiment tracking will no-op.")

    @contextmanager
    def start_run(self, run_name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        self._mlflow.set_experiment(self.experiment_name)
        with self._mlflow.start_run(run_name=run_name):
            yield

    def log_params(self, params: dict[str, Any]) -> None:
        if self.enabled:
            self._mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        if self.enabled:
            self._mlflow.log_metrics(metrics)

    def log_artifact(self, path: str | Path) -> None:
        if self.enabled and Path(path).exists():
            self._mlflow.log_artifact(str(path))

