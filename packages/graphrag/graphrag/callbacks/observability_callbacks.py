# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Workflow callbacks that report run metrics to Weights & Biases."""

import importlib
import logging
import time
from typing import Any

from graphrag.callbacks.workflow_callbacks import WorkflowCallbacks
from graphrag.index.typing.pipeline_run_result import PipelineRunResult
from graphrag.logger.progress import Progress

logger = logging.getLogger(__name__)


class ObservabilityCallbacks(WorkflowCallbacks):
    """Log pipeline timings, counts, and security events to wandb.

    Requires the optional ``wandb`` dependency (``graphrag[observability]``).
    """

    def __init__(self) -> None:
        """Start a wandb run unless one is already active."""
        # Imported lazily so graphrag works without the optional dependency.
        self._wandb: Any = importlib.import_module("wandb")
        self.pipeline_start_time: float | None = None
        self.workflow_times: dict[str, float] = {}

        if self._wandb.run is None:
            self._wandb.init(
                project="SecurityGraphRAG",
                name="GraphRAG-Run",
            )

    def log_metric(self, name: str, value: Any) -> None:
        """Log a single named value."""
        self._wandb.log({name: value})

    def pipeline_start(self, names: list[str]) -> None:
        """Record the pipeline start time."""
        self.pipeline_start_time = time.time()

    def pipeline_end(self, results: list[PipelineRunResult]) -> None:
        """Log the total pipeline time."""
        if self.pipeline_start_time is not None:
            self.log_metric("pipeline_time", time.time() - self.pipeline_start_time)

    def workflow_start(self, name: str, instance: object) -> None:
        """Record a workflow start time."""
        self.workflow_times[name] = time.time()

    def workflow_end(self, name: str, instance: object) -> None:
        """Log the time a workflow took."""
        elapsed = time.time() - self.workflow_times[name]
        self.log_metric(f"workflow/{name}", elapsed)

    def progress(self, progress: Progress) -> None:
        """Ignore progress updates; only timings and counts are logged."""

    def pipeline_error(self, error: BaseException) -> None:
        """Log a pipeline error."""
        self.log_metric("pipeline_error", str(error))

    def log_entity_count(self, count: int) -> None:
        """Log the number of entities."""
        self.log_metric("num_entities", count)

    def log_relationship_count(self, count: int) -> None:
        """Log the number of relationships."""
        self.log_metric("num_relationships", count)

    def log_embedding_count(self, count: int) -> None:
        """Log the number of embeddings."""
        self.log_metric("num_embeddings", count)

    def log_community_count(self, count: int) -> None:
        """Log the number of communities."""
        self.log_metric("num_communities", count)

    def log_security_event(self, name: str, count: int) -> None:
        """Log a security-pipeline counter, e.g. "documents_blocked"."""
        self.log_metric(f"security/{name}", count)


def create_observability_callbacks() -> ObservabilityCallbacks | None:
    """Create the wandb callbacks, or return None if wandb is unusable.

    Observability is best-effort: a missing package, missing credentials, or an
    unreachable wandb server must not prevent indexing.
    """
    try:
        return ObservabilityCallbacks()
    except ModuleNotFoundError as e:
        if e.name != "wandb":
            raise
        logger.info("wandb is not installed; observability callbacks are disabled.")
    except Exception as e:  # noqa: BLE001
        logger.warning("wandb could not start; observability is disabled: %s", e)
    return None
