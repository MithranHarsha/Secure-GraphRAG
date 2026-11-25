import time
import wandb


class ObservabilityCallbacks:
    def __init__(self):
        self.pipeline_start_time = None
        self.workflow_times = {}

        if wandb.run is None:
            wandb.init(
                project="SecurityGraphRAG",
                name="GraphRAG-Run",
            )

    def log_metric(self, name, value):
        wandb.log({name: value})

    def pipeline_start(self, names):
        self.pipeline_start_time = time.time()

    def pipeline_end(self, results):
        elapsed = time.time() - self.pipeline_start_time

        self.log_metric("pipeline_time", elapsed)

    def workflow_start(self, name, instance):
        self.workflow_times[name] = time.time()

    def workflow_end(self, name, instance):
        elapsed = time.time() - self.workflow_times[name]

        self.log_metric(f"workflow/{name}", elapsed)

    def pipeline_error(self, error):
        self.log_metric("pipeline_error", str(error))

    def log_entity_count(self, count):
        wandb.log({
            "num_entities": count
        })


    def log_relationship_count(self, count):
        wandb.log({
            "num_relationships": count
        })


    def log_embedding_count(self, count):
        wandb.log({
            "num_embeddings": count
        })


    def log_community_count(self, count):
        wandb.log({
            "num_communities": count
        })

    def log_security_event(self, name, count):
        """Log a security-pipeline counter, e.g. "documents_blocked"."""
        wandb.log({
            f"security/{name}": count
        })