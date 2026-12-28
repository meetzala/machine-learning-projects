import json
import logging
import os
import sys
from dataclasses import dataclass
from typing import Any

import matplotlib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use(
    "Agg"
)  # headless backend: avoids tkinter/Tcl crashes in joblib worker processes
import matplotlib.pyplot as plt
import seaborn as sns

from mlprojects.exception import CustomException
from mlprojects.logger import logging
from mlprojects.utils import load_object


@dataclass
class ModelEvaluationConfig:
    metrics: list[str] = None
    threshold_optimization: bool = True
    business_metric: str = "f1_score"
    report_path: str = os.path.join("artifacts", "evaluation_report.html")
    metrics_path: str = os.path.join("artifacts", "evaluation_metrics.json")
    plots_dir: str = os.path.join("artifacts", "evaluation_plots")


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig = None):
        self.config = config or ModelEvaluationConfig()
        if self.config.metrics is None:
            self.config.metrics = [
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
            ]

        os.makedirs(self.config.plots_dir, exist_ok=True)

    def initiate_model_evaluation(
        self, model_path: str, test_array_path: str, preprocessor_path: str
    ) -> dict[str, Any]:
        """
        Evaluate model on test set, generate metrics and visualizations.
        """
        try:
            logging.info("Starting model evaluation...")

            # Load model and preprocessor
            model = load_object(model_path)
            load_object(preprocessor_path)
            test_array = np.load(test_array_path)

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1].astype(int)

            # Predict
            y_pred = model.predict(X_test)
            y_proba = None
            if hasattr(model, "predict_proba"):
                y_proba = model.predict_proba(X_test)[:, 1]

            # Calculate metrics
            metrics = self._calculate_metrics(y_test, y_pred, y_proba)

            # Threshold optimization
            optimal_threshold = 0.5
            if self.config.threshold_optimization and y_proba is not None:
                optimal_threshold = self._optimize_threshold(y_test, y_proba)
                y_pred_optimized = (y_proba >= optimal_threshold).astype(int)
                optimized_metrics = self._calculate_metrics(
                    y_test, y_pred_optimized, y_proba
                )
                metrics["optimized"] = optimized_metrics
                metrics["optimal_threshold"] = optimal_threshold

            # Generate plots
            plot_paths = self._generate_plots(
                y_test, y_pred, y_proba, optimal_threshold
            )

            # Compile results
            results = {
                "model_path": model_path,
                "model_type": type(model).__name__,
                "metrics": metrics,
                "plots": plot_paths,
                "test_samples": len(y_test),
                "class_distribution": np.bincount(y_test).tolist(),
            }

            # Save metrics
            os.makedirs(os.path.dirname(self.config.metrics_path), exist_ok=True)
            with open(self.config.metrics_path, "w") as f:
                json.dump(results, f, indent=2, default=str)

            # Generate HTML report
            self._generate_html_report(results)

            logging.info(f"Model evaluation completed. Key metrics: {metrics}")
            return results

        except Exception as e:
            raise CustomException(e, sys)

    def _calculate_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray = None
    ) -> dict[str, float]:
        """Calculate comprehensive evaluation metrics."""
        metrics = {}

        metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
        metrics["precision"] = float(
            precision_score(y_true, y_pred, average="weighted", zero_division=0)
        )
        metrics["recall"] = float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        )
        metrics["f1_score"] = float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        )

        if y_proba is not None and len(np.unique(y_true)) == 2:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))

            # Precision-Recall AUC
            precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
            metrics["pr_auc"] = float(auc(recall_vals, precision_vals))

            # Log loss
            from sklearn.metrics import log_loss

            metrics["log_loss"] = float(log_loss(y_true, y_proba))

        # Per-class metrics
        report = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
        metrics["per_class"] = report

        return metrics

    def _optimize_threshold(self, y_true: np.ndarray, y_proba: np.ndarray) -> float:
        """Find optimal threshold for business metric."""
        precision_vals, recall_vals, thresholds = precision_recall_curve(
            y_true, y_proba
        )

        # F1 for each threshold
        f1_scores = (
            2 * (precision_vals * recall_vals) / (precision_vals + recall_vals + 1e-10)
        )

        # Find threshold maximizing F1 (or business metric)
        if self.config.business_metric == "f1_score":
            optimal_idx = np.argmax(f1_scores[:-1])  # Exclude last point
        elif self.config.business_metric == "precision":
            optimal_idx = np.argmax(precision_vals[:-1])
        elif self.config.business_metric == "recall":
            optimal_idx = np.argmax(recall_vals[:-1])
        else:
            optimal_idx = np.argmax(f1_scores[:-1])

        return float(thresholds[optimal_idx])

    def _generate_plots(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: np.ndarray = None,
        optimal_threshold: float = 0.5,
    ) -> dict[str, str]:
        """Generate evaluation plots."""
        plot_paths = {}

        # 1. Confusion Matrix
        cm_path = os.path.join(self.config.plots_dir, "confusion_matrix.png")
        self._plot_confusion_matrix(y_true, y_pred, cm_path)
        plot_paths["confusion_matrix"] = cm_path

        # 2. ROC Curve
        if y_proba is not None and len(np.unique(y_true)) == 2:
            roc_path = os.path.join(self.config.plots_dir, "roc_curve.png")
            self._plot_roc_curve(y_true, y_proba, roc_path)
            plot_paths["roc_curve"] = roc_path

            # 3. Precision-Recall Curve
            pr_path = os.path.join(self.config.plots_dir, "pr_curve.png")
            self._plot_pr_curve(y_true, y_proba, pr_path)
            plot_paths["pr_curve"] = pr_path

            # 4. Threshold Analysis
            thresh_path = os.path.join(self.config.plots_dir, "threshold_analysis.png")
            self._plot_threshold_analysis(
                y_true, y_proba, optimal_threshold, thresh_path
            )
            plot_paths["threshold_analysis"] = thresh_path

        # 5. Prediction Distribution
        dist_path = os.path.join(self.config.plots_dir, "prediction_distribution.png")
        self._plot_prediction_distribution(y_pred, y_proba, dist_path)
        plot_paths["prediction_distribution"] = dist_path

        return plot_paths

    def _plot_confusion_matrix(self, y_true, y_pred, save_path):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
        )
        plt.title("Confusion Matrix")
        plt.ylabel("Actual")
        plt.xlabel("Predicted")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def _plot_roc_curve(self, y_true, y_proba, save_path):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.3f})")
        plt.plot([0, 1], [0, 1], "k--", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def _plot_pr_curve(self, y_true, y_proba, save_path):
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        pr_auc = auc(recall, precision)

        plt.figure(figsize=(6, 5))
        plt.plot(recall, precision, label=f"PR (AUC = {pr_auc:.3f})")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def _plot_threshold_analysis(self, y_true, y_proba, optimal_threshold, save_path):
        thresholds = np.linspace(0, 1, 101)
        precisions, recalls, f1s = [], [], []

        for thresh in thresholds:
            y_pred_thresh = (y_proba >= thresh).astype(int)
            precisions.append(precision_score(y_true, y_pred_thresh, zero_division=0))
            recalls.append(recall_score(y_true, y_pred_thresh, zero_division=0))
            f1s.append(f1_score(y_true, y_pred_thresh, zero_division=0))

        plt.figure(figsize=(8, 5))
        plt.plot(thresholds, precisions, label="Precision")
        plt.plot(thresholds, recalls, label="Recall")
        plt.plot(thresholds, f1s, label="F1 Score")
        plt.axvline(
            optimal_threshold,
            color="red",
            linestyle="--",
            label=f"Optimal ({optimal_threshold:.2f})",
        )
        plt.xlabel("Threshold")
        plt.ylabel("Score")
        plt.title("Threshold Analysis")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def _plot_prediction_distribution(self, y_pred, y_proba, save_path):
        _fig, axes = plt.subplots(1, 2 if y_proba is not None else 1, figsize=(10, 4))

        # Class distribution
        unique, counts = np.unique(y_pred, return_counts=True)
        axes[0].bar(unique, counts, color=["skyblue", "lightcoral"])
        axes[0].set_xlabel("Predicted Class")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Prediction Distribution")

        if y_proba is not None:
            axes[1].hist(
                y_proba, bins=30, alpha=0.7, color="steelblue", edgecolor="black"
            )
            axes[1].set_xlabel("Predicted Probability (Class 1)")
            axes[1].set_ylabel("Frequency")
            axes[1].set_title("Probability Distribution")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def _generate_html_report(self, results: dict):
        """Generate HTML evaluation report."""
        metrics = results["metrics"]

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Model Evaluation Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
        h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin: 20px 0; }}
        .metric-card {{ background: #f8f9fa; padding: 20px; border-radius: 8px; border-left: 4px solid #4CAF50; text-align: center; }}
        .metric-value {{ font-size: 32px; font-weight: bold; color: #333; }}
        .metric-label {{ font-size: 14px; color: #666; margin-top: 5px; }}
        .plot {{ margin: 20px 0; text-align: center; }}
        .plot img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
    </style>
</head>
<body>
    <h1>📈 Model Evaluation Report</h1>
    <p><strong>Model:</strong> {results['model_type']} | <strong>Test Samples:</strong> {results['test_samples']}</p>

    <h2>Key Metrics</h2>
    <div class="metric-grid">
"""

        key_metrics = [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "pr_auc",
        ]
        for metric in key_metrics:
            if metric in metrics:
                html += f"""
        <div class="metric-card">
            <div class="metric-value">{metrics[metric]:.4f}</div>
            <div class="metric-label">{metric.replace('_', ' ').title()}</div>
        </div>
"""

        if "optimized" in metrics:
            html += f"""
        <div class="metric-card" style="border-left-color: #ff9800;">
            <div class="metric-value">{metrics['optimized'].get('f1_score', 0):.4f}</div>
            <div class="metric-label">Optimized F1 (thresh={metrics.get('optimal_threshold', 0.5):.2f})</div>
        </div>
"""

        html += """
    </div>

    <h2>Plots</h2>
"""

        for plot_name, plot_path in results.get("plots", {}).items():
            rel_path = os.path.relpath(
                plot_path, os.path.dirname(self.config.report_path)
            )
            html += f"""
    <div class="plot">
        <h3>{plot_name.replace('_', ' ').title()}</h3>
        <img src="{rel_path}" alt="{plot_name}">
    </div>
"""

        html += """
    <h2>Per-Class Metrics</h2>
    <table>
        <tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr>
"""

        if "per_class" in metrics:
            for class_name, class_metrics in metrics["per_class"].items():
                if isinstance(class_metrics, dict) and "precision" in class_metrics:
                    html += f"""
        <tr>
            <td>{class_name}</td>
            <td>{class_metrics['precision']:.4f}</td>
            <td>{class_metrics['recall']:.4f}</td>
            <td>{class_metrics['f1-score']:.4f}</td>
            <td>{int(class_metrics['support'])}</td>
        </tr>
"""

        html += """
    </table>
</body>
</html>
"""

        with open(self.config.report_path, "w") as f:
            f.write(html)

        logging.info(f"Evaluation report saved to {self.config.report_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    config = ModelEvaluationConfig()
    evaluator = ModelEvaluation(config)
    # This would need actual model and data to run
    print("ModelEvaluation component ready. Run via training pipeline.")
