"""DVC stage: model training."""

import logging

from mlprojects.logger import logging
from mlprojects.pipelines.training_pipeline import TrainingPipeline


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    pipeline = TrainingPipeline()
    result = pipeline.run_model_training(
        train_array_path="artifacts/train_array.npy",
        test_array_path="artifacts/test_array.npy",
        preprocessor_path="artifacts/preprocessor.pkl",
    )
    logging.info(
        f"Model training stage complete: {result['model_report']['best_model']}"
    )


if __name__ == "__main__":
    main()
