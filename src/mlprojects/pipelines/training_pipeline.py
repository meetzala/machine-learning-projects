import json
import logging
import os
import pickle
import sys
from typing import Any

import mlflow.sklearn
import numpy as np
import pandas as pd

import mlflow

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from mlprojects.components.data_ingestion import DataIngestion
from mlprojects.components.data_transformation import DataTransformation
from mlprojects.components.data_validation import DataValidation
from mlprojects.components.model_evaluation import ModelEvaluation
from mlprojects.components.model_trainer import ModelTrainer
from mlprojects.config.configuration import ConfigurationManager
from mlprojects.exception import CustomException
from mlprojects.logger import logging


class TrainingPipeline:
    """
    End-to-end training pipeline orchestrating all components.
    Integrates with MLflow for experiment tracking and model registry.
    """

    def __init__(self, config_manager: ConfigurationManager = None):
        self.config_manager = config_manager or ConfigurationManager()
        self._setup_mlflow()

    def _setup_mlflow(self):
        """Configure MLflow tracking."""
        mlflow_config = self.config_manager.get_mlflow_config()
        mlflow.set_tracking_uri(mlflow_config.tracking_uri)
        mlflow.set_experiment(mlflow_config.experiment_name)
        mlflow.sklearn.autolog(
            log_input_examples=True,
            log_model_signatures=True,
            log_models=True,
            registered_model_name=mlflow_config.registered_model_name,
        )
        logging.info(
            f"MLflow configured: {mlflow_config.tracking_uri}, experiment: {mlflow_config.experiment_name}"
        )

    def run_data_ingestion(self) -> dict[str, str]:
        """Execute data ingestion stage."""
        logging.info("=" * 50)
        logging.info("STAGE 1: Data Ingestion")
        logging.info("=" * 50)

        data_ingestion_config = self.config_manager.get_data_ingestion_config()
        data_ingestion = DataIngestion(config=data_ingestion_config)
        train_data_path, test_data_path = data_ingestion.initiate_data_ingestion()

        logging.info(
            f"Data ingestion completed. Train: {train_data_path}, Test: {test_data_path}"
        )
        return {"train_data_path": train_data_path, "test_data_path": test_data_path}

    def run_data_validation(self, train_path: str, test_path: str) -> dict[str, Any]:
        """Execute data validation stage."""
        logging.info("=" * 50)
        logging.info("STAGE 2: Data Validation")
        logging.info("=" * 50)

        data_validation_config = self.config_manager.get_data_validation_config()
        data_validation = DataValidation(config=data_validation_config)
        validation_status = data_validation.initiate_data_validation(
            train_path, test_path
        )

        logging.info(f"Data validation completed. Status: {validation_status}")
        return {"validation_status": validation_status}

    def run_data_transformation(
        self, train_path: str, test_path: str
    ) -> dict[str, str]:
        """Execute data transformation stage."""
        logging.info("=" * 50)
        logging.info("STAGE 3: Data Transformation")
        logging.info("=" * 50)

        data_transformation_config = (
            self.config_manager.get_data_transformation_config()
        )
        data_transformation = DataTransformation(config=data_transformation_config)
        train_arr, test_arr, preprocessor_path = (
            data_transformation.initiate_data_transformation(train_path, test_path)
        )

        # Save reference data for drift detection
        self._save_reference_data(train_arr, preprocessor_path)

        logging.info(
            f"Data transformation completed. Preprocessor: {preprocessor_path}"
        )
        return {
            "train_array_path": train_arr,
            "test_array_path": test_arr,
            "preprocessor_path": preprocessor_path,
        }

    def _save_reference_data(self, train_array_path: str, preprocessor_path: str):
        """Save reference data for future drift detection."""
        try:
            train_array = np.load(train_array_path)
            with open(preprocessor_path, "rb") as f:
                preprocessor = pickle.load(f)

            # Convert to DataFrame for Evidently
            feature_names = getattr(preprocessor, "feature_names_in_", None)
            if feature_names is None:
                feature_names = [
                    f"feature_{i}" for i in range(train_array.shape[1] - 1)
                ]

            df = pd.DataFrame(train_array[:, :-1], columns=feature_names)
            df["target"] = train_array[:, -1]

            # Save as parquet for drift detection
            ref_path = "artifacts/reference_data.parquet"
            os.makedirs(os.path.dirname(ref_path), exist_ok=True)
            df.to_parquet(ref_path, index=False)

            # Save metadata
            metadata = {
                "saved_at": pd.Timestamp.utcnow().isoformat(),
                "shape": df.shape,
                "columns": df.columns.tolist(),
                "target_column": "target",
                "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            }
            meta_path = ref_path.replace(".parquet", "_metadata.json")
            with open(meta_path, "w") as f:
                json.dump(metadata, f, indent=2)

            logging.info(f"Reference data saved for drift detection: {ref_path}")

        except Exception as e:
            logging.warning(f"Could not save reference data: {e}")

    def run_model_training(
        self, train_array_path: str, test_array_path: str, preprocessor_path: str
    ) -> dict[str, Any]:
        """Execute model training with MLflow tracking."""
        logging.info("=" * 50)
        logging.info("STAGE 4: Model Training (with MLflow)")
        logging.info("=" * 50)

        model_trainer_config = self.config_manager.get_model_trainer_config()
        model_trainer = ModelTrainer(config=model_trainer_config)

        model_path, model_report = model_trainer.initiate_model_trainer(
            train_array=np.load(train_array_path),
            test_array=np.load(test_array_path),
            preprocessor_path=preprocessor_path,
        )

        logging.info(
            f"Model training completed. Best model: {model_report['best_model']}"
        )
        return {"model_path": model_path, "model_report": model_report}

    def run_model_evaluation(
        self, model_path: str, test_array_path: str, preprocessor_path: str
    ) -> dict[str, Any]:
        """Execute model evaluation."""
        logging.info("=" * 50)
        logging.info("STAGE 5: Model Evaluation")
        logging.info("=" * 50)

        model_evaluation_config = self.config_manager.get_model_evaluation_config()
        model_evaluation = ModelEvaluation(config=model_evaluation_config)

        evaluation_results = model_evaluation.initiate_model_evaluation(
            model_path=model_path,
            test_array_path=test_array_path,
            preprocessor_path=preprocessor_path,
        )

        logging.info(f"Model evaluation completed. Metrics: {evaluation_results}")
        return evaluation_results

    def run_deployment_gate(
        self, evaluation_results: dict[str, Any], model_report: dict[str, Any]
    ) -> dict[str, Any]:
        """Check if model meets deployment criteria."""
        logging.info("=" * 50)
        logging.info("STAGE 6: Deployment Gate")
        logging.info("=" * 50)

        deploy_config = self.config_manager.get_deploy_config()
        thresholds = {
            "f1_score": deploy_config.min_f1_score,
            "precision": deploy_config.min_precision,
            "recall": deploy_config.min_recall,
            "roc_auc": deploy_config.min_roc_auc,
        }

        # Use evaluation metrics (more reliable than training metrics)
        metrics = evaluation_results.get("metrics", {})
        require_all = deploy_config.require_all

        passed = []
        failed = []

        for metric_name, threshold in thresholds.items():
            value = metrics.get(metric_name, 0)
            if value >= threshold:
                passed.append(f"{metric_name}={value:.4f} >= {threshold}")
            else:
                failed.append(f"{metric_name}={value:.4f} < {threshold}")

        approved = len(failed) == 0 if require_all else len(passed) > 0

        result = {
            "approved": approved,
            "require_all": require_all,
            "thresholds": thresholds,
            "metrics": metrics,
            "passed": passed,
            "failed": failed,
            "reason": (
                "All thresholds met"
                if approved
                else f"Failed thresholds: {', '.join(failed)}"
            ),
        }

        # Save deployment status
        status_path = "artifacts/deployment_status.json"
        os.makedirs(os.path.dirname(status_path), exist_ok=True)
        with open(status_path, "w") as f:
            json.dump(result, f, indent=2)

        if approved:
            logging.info(f"✅ DEPLOYMENT APPROVED: {result['reason']}")
        else:
            logging.warning(f"❌ DEPLOYMENT REJECTED: {result['reason']}")

        return result

    def run_full_pipeline(self) -> dict[str, Any]:
        """Execute the complete training pipeline."""
        logging.info("🚀 Starting Full Training Pipeline")
        logging.info("=" * 60)

        try:
            # Stage 1: Data Ingestion
            ingestion_result = self.run_data_ingestion()

            # Stage 2: Data Validation
            validation_result = self.run_data_validation(
                ingestion_result["train_data_path"], ingestion_result["test_data_path"]
            )

            if not validation_result["validation_status"]:
                raise CustomException("Data validation failed. Pipeline aborted.")

            # Stage 3: Data Transformation
            transformation_result = self.run_data_transformation(
                ingestion_result["train_data_path"], ingestion_result["test_data_path"]
            )

            # Stage 4: Model Training
            training_result = self.run_model_training(
                transformation_result["train_array_path"],
                transformation_result["test_array_path"],
                transformation_result["preprocessor_path"],
            )

            # Stage 5: Model Evaluation
            evaluation_result = self.run_model_evaluation(
                training_result["model_path"],
                transformation_result["test_array_path"],
                transformation_result["preprocessor_path"],
            )

            # Stage 6: Deployment Gate
            deployment_result = self.run_deployment_gate(
                evaluation_result, training_result["model_report"]
            )

            # Summary
            summary = {
                "pipeline_status": "completed",
                "model_path": training_result["model_path"],
                "model_report": training_result["model_report"],
                "evaluation_metrics": evaluation_result,
                "deployment_status": deployment_result,
            }

            logging.info("=" * 60)
            logging.info("🎉 PIPELINE COMPLETED SUCCESSFULLY")
            logging.info(f"Best Model: {training_result['model_report']['best_model']}")
            logging.info(
                f"Deployment: {'APPROVED' if deployment_result['approved'] else 'REJECTED'}"
            )
            logging.info("=" * 60)

            return summary

        except Exception as e:
            logging.error(f"Pipeline failed: {e}")
            raise CustomException(e, sys)


def main():
    """Entry point for DVC pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    pipeline = TrainingPipeline()
    result = pipeline.run_full_pipeline()

    # Print summary for CI/CD
    print(
        json.dumps(
            {
                "status": result["pipeline_status"],
                "model": result["model_report"]["best_model"],
                "f1_score": result["model_report"]["best_f1_score"],
                "deployment_approved": result["deployment_status"]["approved"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
