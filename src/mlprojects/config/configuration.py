import os
from dataclasses import dataclass

from mlprojects.logger import logging
from mlprojects.utils import read_yaml


@dataclass
class DataIngestionConfig:
    raw_data_path: str
    train_data_path: str
    test_data_path: str
    source_url: str
    test_size: float
    random_state: int
    target_column: str


@dataclass
class DataValidationConfig:
    missing_threshold: float
    correlation_threshold: float
    drift_threshold: float
    generate_report: bool
    report_path: str
    metrics_path: str


@dataclass
class DataTransformationConfig:
    numerical_features: list
    categorical_features: list
    target_column: str
    scaling_method: str
    encoding_method: str
    handle_imbalance: bool
    sampling_strategy: str
    preprocessor_path: str
    train_array_path: str
    test_array_path: str
    metadata_path: str


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str
    model_report_file_path: str
    mlflow_experiment_name: str


@dataclass
class ModelEvaluationConfig:
    metrics: list
    threshold_optimization: bool
    business_metric: str
    report_path: str
    metrics_path: str
    plots_dir: str


@dataclass
class DeployConfig:
    min_f1_score: float
    min_precision: float
    min_recall: float
    min_roc_auc: float
    require_all: bool


@dataclass
class MLflowConfig:
    tracking_uri: str
    experiment_name: str
    registry_uri: str
    auto_log: bool
    registered_model_name: str


@dataclass
class APIConfig:
    host: str
    port: int
    workers: int
    timeout: int
    max_batch_size: int


@dataclass
class DriftConfig:
    reference_data_path: str
    current_data_path: str
    drift_threshold: float
    min_samples: int
    check_frequency: str


class ConfigurationManager:
    """
    Centralized configuration management.
    Loads from params.yaml and provides typed config objects.
    """

    def __init__(
        self,
        params_filepath: str = "params.yaml",
        config_filepath: str = "configs/config.yaml",
    ):
        self.params_filepath = params_filepath
        self.config_filepath = config_filepath

        self.params = read_yaml(params_filepath)
        self.config = (
            read_yaml(config_filepath) if os.path.exists(config_filepath) else {}
        )

        logging.info(f"Configuration loaded from {params_filepath}")

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        params = self.params.get("data_ingestion", {})
        config = self.config.get("data_ingestion") or {}

        return DataIngestionConfig(
            raw_data_path=config.get(
                "raw_data_path", params.get("raw_data_path", "artifacts/raw_data.csv")
            ),
            train_data_path=config.get(
                "train_data_path", params.get("train_data_path", "artifacts/train.csv")
            ),
            test_data_path=config.get(
                "test_data_path", params.get("test_data_path", "artifacts/test.csv")
            ),
            source_url=config.get("source_url", params.get("source_url", "")),
            test_size=config.get("test_size", params.get("test_size", 0.2)),
            random_state=config.get("random_state", params.get("random_state", 42)),
            target_column=config.get(
                "target_column", params.get("target_column", "target")
            ),
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        params = self.params.get("data_validation", {})
        config = self.config.get("data_validation") or {}

        return DataValidationConfig(
            missing_threshold=config.get(
                "missing_threshold", params.get("missing_threshold", 0.5)
            ),
            correlation_threshold=config.get(
                "correlation_threshold", params.get("correlation_threshold", 0.95)
            ),
            drift_threshold=config.get(
                "drift_threshold", params.get("drift_threshold", 0.3)
            ),
            generate_report=config.get(
                "generate_report", params.get("generate_report", True)
            ),
            report_path=config.get(
                "report_path",
                params.get("report_path", "artifacts/validation_report.html"),
            ),
            metrics_path=config.get(
                "metrics_path",
                params.get("metrics_path", "artifacts/validation_metrics.json"),
            ),
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        params = self.params.get("data_transformation", {})
        config = self.config.get("data_transformation") or {}

        return DataTransformationConfig(
            numerical_features=config.get(
                "numerical_features", params.get("numerical_features", [])
            ),
            categorical_features=config.get(
                "categorical_features", params.get("categorical_features", [])
            ),
            target_column=config.get(
                "target_column", params.get("target_column", "target")
            ),
            scaling_method=config.get(
                "scaling_method", params.get("scaling_method", "standard")
            ),
            encoding_method=config.get(
                "encoding_method", params.get("encoding_method", "onehot")
            ),
            handle_imbalance=config.get(
                "handle_imbalance", params.get("handle_imbalance", True)
            ),
            sampling_strategy=config.get(
                "sampling_strategy", params.get("sampling_strategy", "auto")
            ),
            preprocessor_path=config.get(
                "preprocessor_path",
                params.get("preprocessor_path", "artifacts/preprocessor.pkl"),
            ),
            train_array_path=config.get(
                "train_array_path",
                params.get("train_array_path", "artifacts/train_array.npy"),
            ),
            test_array_path=config.get(
                "test_array_path",
                params.get("test_array_path", "artifacts/test_array.npy"),
            ),
            metadata_path=config.get(
                "metadata_path",
                params.get("metadata_path", "artifacts/transformation_metadata.json"),
            ),
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        params = self.params.get("model", {})
        config = self.config.get("model_trainer") or {}

        return ModelTrainerConfig(
            trained_model_file_path=config.get(
                "trained_model_file_path",
                params.get("trained_model_file_path", "artifacts/model.pkl"),
            ),
            model_report_file_path=config.get(
                "model_report_file_path",
                params.get("model_report_file_path", "artifacts/model_report.json"),
            ),
            mlflow_experiment_name=config.get(
                "mlflow_experiment_name",
                params.get("mlflow_experiment_name", "mlproject-training"),
            ),
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        params = self.params.get("evaluation", {})
        config = self.config.get("model_evaluation") or {}

        return ModelEvaluationConfig(
            metrics=config.get(
                "metrics",
                params.get(
                    "metrics",
                    ["accuracy", "precision", "recall", "f1_score", "roc_auc"],
                ),
            ),
            threshold_optimization=config.get(
                "threshold_optimization", params.get("threshold_optimization", True)
            ),
            business_metric=config.get(
                "business_metric", params.get("business_metric", "f1_score")
            ),
            report_path=config.get(
                "report_path",
                params.get("report_path", "artifacts/evaluation_report.html"),
            ),
            metrics_path=config.get(
                "metrics_path",
                params.get("metrics_path", "artifacts/evaluation_metrics.json"),
            ),
            plots_dir=config.get(
                "plots_dir", params.get("plots_dir", "artifacts/evaluation_plots")
            ),
        )

    def get_deploy_config(self) -> DeployConfig:
        params = self.params.get("deploy", {})
        config = self.config.get("deploy") or {}

        return DeployConfig(
            min_f1_score=config.get("min_f1_score", params.get("min_f1_score", 0.75)),
            min_precision=config.get(
                "min_precision", params.get("min_precision", 0.70)
            ),
            min_recall=config.get("min_recall", params.get("min_recall", 0.70)),
            min_roc_auc=config.get("min_roc_auc", params.get("min_roc_auc", 0.80)),
            require_all=config.get("require_all", params.get("require_all", True)),
        )

    def get_mlflow_config(self) -> MLflowConfig:
        params = self.params.get("mlflow", {})
        config = self.config.get("mlflow") or {}

        return MLflowConfig(
            tracking_uri=config.get(
                "tracking_uri", params.get("tracking_uri", "sqlite:///mlflow/mlflow.db")
            ),
            experiment_name=config.get(
                "experiment_name", params.get("experiment_name", "mlproject-training")
            ),
            registry_uri=config.get(
                "registry_uri", params.get("registry_uri", "sqlite:///mlflow/mlflow.db")
            ),
            auto_log=config.get("auto_log", params.get("auto_log", True)),
            registered_model_name=config.get(
                "registered_model_name",
                params.get("registered_model_name", "mlproject-model"),
            ),
        )

    def get_api_config(self) -> APIConfig:
        params = self.params.get("api", {})
        config = self.config.get("api") or {}

        return APIConfig(
            host=config.get("host", params.get("host", "0.0.0.0")),
            port=config.get("port", params.get("port", 8000)),
            workers=config.get("workers", params.get("workers", 4)),
            timeout=config.get("timeout", params.get("timeout", 30)),
            max_batch_size=config.get(
                "max_batch_size", params.get("max_batch_size", 100)
            ),
        )

    def get_drift_config(self) -> DriftConfig:
        params = self.params.get("drift", {})
        config = self.config.get("drift") or {}

        return DriftConfig(
            reference_data_path=config.get(
                "reference_data_path",
                params.get("reference_data_path", "artifacts/reference_data.parquet"),
            ),
            current_data_path=config.get(
                "current_data_path",
                params.get("current_data_path", "artifacts/current_data.parquet"),
            ),
            drift_threshold=config.get(
                "drift_threshold", params.get("drift_threshold", 0.3)
            ),
            min_samples=config.get("min_samples", params.get("min_samples", 100)),
            check_frequency=config.get(
                "check_frequency", params.get("check_frequency", "daily")
            ),
        )


# Global instance
_config_manager: ConfigurationManager | None = None


def get_config_manager() -> ConfigurationManager:
    """Get or create global configuration manager."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigurationManager()
    return _config_manager
