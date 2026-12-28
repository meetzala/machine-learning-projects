import json
import os
import sys
from dataclasses import dataclass
from typing import Any

import mlflow.sklearn
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV

import mlflow
from mlprojects.exception import CustomException
from mlprojects.logger import logging
from mlprojects.utils import save_object


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")
    model_report_file_path: str = os.path.join("artifacts", "model_report.json")
    mlflow_experiment_name: str = "mlproject-training"


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig = None):
        self.config = config or ModelTrainerConfig()
        self._setup_mlflow()

    def _setup_mlflow(self):
        """Configure MLflow tracking."""
        mlflow.set_experiment(self.config.mlflow_experiment_name)
        mlflow.sklearn.autolog(
            log_input_examples=True,
            log_model_signatures=True,
            log_models=True,
            registered_model_name="mlproject-model",
        )

    def _get_models_and_params(self) -> dict[str, tuple[Any, dict]]:
        """Define models and their hyperparameter grids."""
        return {
            "logistic_regression": (
                LogisticRegression(max_iter=1000, random_state=42),
                {"C": [0.01, 0.1, 1, 10], "solver": ["lbfgs", "liblinear"]},
            ),
            "random_forest": (
                RandomForestClassifier(random_state=42, n_jobs=-1),
                {
                    "n_estimators": [100, 200],
                    "max_depth": [None, 10, 20],
                    "min_samples_split": [2, 5],
                    "min_samples_leaf": [1, 2],
                },
            ),
            "gradient_boosting": (
                GradientBoostingClassifier(random_state=42),
                {
                    "n_estimators": [100, 200],
                    "learning_rate": [0.01, 0.1],
                    "max_depth": [3, 5],
                    "subsample": [0.8, 1.0],
                },
            ),
        }

    def _evaluate_model(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray = None
    ) -> dict[str, float]:
        """Calculate comprehensive evaluation metrics."""
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(
                y_true, y_pred, average="weighted", zero_division=0
            ),
            "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1_score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        }
        if y_proba is not None and len(np.unique(y_true)) == 2:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
        return metrics

    def initiate_model_trainer(
        self, train_array: np.ndarray, test_array: np.ndarray, preprocessor_path: str
    ) -> tuple[str, dict[str, float]]:
        """
        Train multiple models with hyperparameter tuning, log to MLflow,
        and return the best model path and its metrics.
        """
        try:
            logging.info("Splitting training and test input data")
            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            models_params = self._get_models_and_params()
            best_model = None
            best_score = 0
            best_model_name = ""
            all_results = {}

            logging.info(
                f"Training {len(models_params)} models with hyperparameter tuning..."
            )

            for model_name, (model, param_grid) in models_params.items():
                with mlflow.start_run(run_name=f"{model_name}_tuning", nested=True):
                    logging.info(f"Training {model_name}...")

                    # Grid search with cross-validation
                    grid_search = GridSearchCV(
                        estimator=model,
                        param_grid=param_grid,
                        cv=5,
                        scoring="f1_weighted",
                        n_jobs=-1,
                        verbose=0,
                    )
                    grid_search.fit(X_train, y_train)

                    best_estimator = grid_search.best_estimator_
                    y_pred = best_estimator.predict(X_test)
                    y_proba = (
                        best_estimator.predict_proba(X_test)
                        if hasattr(best_estimator, "predict_proba")
                        else None
                    )

                    metrics = self._evaluate_model(y_test, y_pred, y_proba)

                    # Log additional metrics to MLflow
                    mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
                    mlflow.log_params(grid_search.best_params_)
                    mlflow.log_param("model_type", model_name)

                    logging.info(
                        f"{model_name} - Best params: {grid_search.best_params_}"
                    )
                    logging.info(f"{model_name} - Test metrics: {metrics}")

                    all_results[model_name] = {
                        "best_params": grid_search.best_params_,
                        "cv_best_score": grid_search.best_score_,
                        "test_metrics": metrics,
                    }

                    # Track best model by F1 score
                    if metrics["f1_score"] > best_score:
                        best_score = metrics["f1_score"]
                        best_model = best_estimator
                        best_model_name = model_name

            # Save best model
            os.makedirs(
                os.path.dirname(self.config.trained_model_file_path), exist_ok=True
            )
            save_object(self.config.trained_model_file_path, best_model)

            # Save model report
            model_report = {
                "best_model": best_model_name,
                "best_f1_score": best_score,
                "all_models": all_results,
                "model_path": self.config.trained_model_file_path,
            }
            with open(self.config.model_report_file_path, "w") as f:
                json.dump(model_report, f, indent=2, default=str)

            # Log best model as artifact in a final run
            with mlflow.start_run(run_name="best_model_selection", nested=False) as run:
                mlflow.log_metrics({"best_f1_score": best_score})
                mlflow.log_param("best_model_name", best_model_name)
                mlflow.log_param("best_f1_score", best_score)
                mlflow.sklearn.log_model(
                    best_model,
                    artifact_path="model",
                    registered_model_name="mlproject-best-model",
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )
                logging.info(
                    f"Best model ({best_model_name}) logged to MLflow with run_id: {run.info.run_id}"
                )

            logging.info(
                f"Model training completed. Best model: {best_model_name} (F1: {best_score:.4f})"
            )
            return self.config.trained_model_file_path, model_report

        except Exception as e:
            raise CustomException(e, sys)
