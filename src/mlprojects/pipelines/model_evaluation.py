"""DVC stage: model evaluation."""

import logging

from mlprojects.logger import logging
from mlprojects.pipelines.training_pipeline import TrainingPipeline


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    pipeline = TrainingPipeline()
    result = pipeline.run_model_evaluation(
        model_path="artifacts/model.pkl",
        test_array_path="artifacts/test_array.npy",
        preprocessor_path="artifacts/preprocessor.pkl",
    )
    logging.info(f"Model evaluation stage complete: {result['metrics']}")


if __name__ == "__main__":
    main()
