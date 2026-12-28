"""DVC stage: deployment gate."""

import json
import logging

from mlprojects.logger import logging
from mlprojects.pipelines.training_pipeline import TrainingPipeline


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    pipeline = TrainingPipeline()

    with open("artifacts/model_report.json") as f:
        model_report = json.load(f)
    with open("artifacts/evaluation_metrics.json") as f:
        evaluation_results = json.load(f)

    result = pipeline.run_deployment_gate(evaluation_results, model_report)
    logging.info(f"Deployment gate: {'APPROVED' if result['approved'] else 'REJECTED'}")


if __name__ == "__main__":
    main()
