import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import pandas as pd

try:
    from evidently import ColumnMapping
    from evidently.metric_preset import (
        DataDriftPreset,
        DataQualityPreset,
        TargetDriftPreset,
    )
    from evidently.metrics import (
        ColumnDriftMetric,
        ColumnQuantileMetric,
        ColumnSummaryMetric,
        DatasetDriftMetric,
        DatasetMissingValuesMetric,
    )
    from evidently.report import Report

    EVIDENTLY_AVAILABLE = True
except Exception:  # evidently may be incompatible with newer Python/pydantic
    ColumnMapping = Report = None  # type: ignore[assignment]
    DataDriftPreset = DataQualityPreset = TargetDriftPreset = None  # type: ignore[assignment]
    ColumnDriftMetric = DatasetDriftMetric = DatasetMissingValuesMetric = None  # type: ignore[assignment]
    ColumnSummaryMetric = ColumnQuantileMetric = None  # type: ignore[assignment]
    EVIDENTLY_AVAILABLE = False

from mlprojects.logger import logging


@dataclass
class DriftDetectorConfig:
    reference_data_path: str = os.path.join("artifacts", "reference_data.parquet")
    current_data_path: str = os.path.join("artifacts", "current_data.parquet")
    drift_report_path: str = os.path.join("artifacts", "drift_report.html")
    drift_metrics_path: str = os.path.join("artifacts", "drift_metrics.json")
    drift_threshold: float = 0.3  # Share of drifted features to trigger alert
    min_samples: int = 100


class DataDriftDetector:
    """
    Detects data drift between reference (training) and current (production) data
    using Evidently AI. Generates HTML reports and JSON metrics for monitoring.
    """

    def __init__(self, config: DriftDetectorConfig = None):
        self.config = config or DriftDetectorConfig()
        self._ensure_directories()

    def _ensure_directories(self):
        """Create necessary directories."""
        for path in [
            self.config.reference_data_path,
            self.config.current_data_path,
            self.config.drift_report_path,
            self.config.drift_metrics_path,
        ]:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def save_reference_data(
        self, data: pd.DataFrame, target_column: str | None = None
    ) -> bool:
        """Save reference (training) data for future drift comparisons."""
        try:
            # Store target column info
            metadata = {
                "saved_at": datetime.now(tz=UTC).isoformat(),
                "shape": data.shape,
                "columns": data.columns.tolist(),
                "dtypes": {col: str(dtype) for col, dtype in data.dtypes.items()},
                "target_column": target_column,
            }

            # Save data and metadata
            data.to_parquet(self.config.reference_data_path, index=False)
            metadata_path = self.config.reference_data_path.replace(
                ".parquet", "_metadata.json"
            )
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            logging.info(
                f"Reference data saved: {data.shape[0]} rows, {data.shape[1]} columns"
            )
            return True

        except Exception as e:
            logging.error(f"Failed to save reference data: {e}")
            return False

    def save_current_data(self, data: pd.DataFrame) -> bool:
        """Save current (production) data for drift detection."""
        try:
            data.to_parquet(self.config.current_data_path, index=False)
            logging.info(f"Current data saved: {data.shape[0]} rows")
            return True
        except Exception as e:
            logging.error(f"Failed to save current data: {e}")
            return False

    def _load_data(
        self,
    ) -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict | None]:
        """Load reference and current data with metadata."""
        try:
            if not os.path.exists(self.config.reference_data_path):
                logging.warning("Reference data not found")
                return None, None, None

            reference_data = pd.read_parquet(self.config.reference_data_path)
            current_data = (
                pd.read_parquet(self.config.current_data_path)
                if os.path.exists(self.config.current_data_path)
                else None
            )

            metadata_path = self.config.reference_data_path.replace(
                ".parquet", "_metadata.json"
            )
            metadata = {}
            if os.path.exists(metadata_path):
                with open(metadata_path, "r") as f:
                    metadata = json.load(f)

            return reference_data, current_data, metadata

        except Exception as e:
            logging.error(f"Failed to load data: {e}")
            return None, None, None

    def _create_column_mapping(self, metadata: dict) -> ColumnMapping:
        """Create Evidently column mapping from metadata."""
        target_column = metadata.get("target_column")
        numerical_features = []
        categorical_features = []

        if metadata.get("dtypes"):
            for col, dtype in metadata["dtypes"].items():
                if col == target_column:
                    continue
                if "int" in dtype or "float" in dtype:
                    numerical_features.append(col)
                else:
                    categorical_features.append(col)

        return ColumnMapping(
            target=target_column,
            prediction=None,
            numerical_features=numerical_features,
            categorical_features=categorical_features,
            datetime_features=[],
            id_column=None,
        )

    def detect_drift(self) -> dict[str, Any]:
        """
        Run drift detection and return results.
        Returns dict with drift status, metrics, and report paths.
        """
        try:
            reference_data, current_data, metadata = self._load_data()

            if reference_data is None:
                return {"status": "error", "message": "Reference data not available"}

            if current_data is None:
                return {"status": "error", "message": "Current data not available"}

            if len(current_data) < self.config.min_samples:
                return {
                    "status": "insufficient_data",
                    "message": f"Need at least {self.config.min_samples} samples, got {len(current_data)}",
                }

            # Align columns
            common_columns = list(
                set(reference_data.columns) & set(current_data.columns)
            )
            reference_data = reference_data[common_columns]
            current_data = current_data[common_columns]

            # Create column mapping
            column_mapping = self._create_column_mapping(metadata or {})

            if not EVIDENTLY_AVAILABLE:
                return {
                    "status": "error",
                    "message": "evidently is not available or incompatible with this Python/pydantic version",
                }
            # Build report with drift and quality metrics
            report = Report(
                metrics=[
                    DataDriftPreset(),
                    DataQualityPreset(),
                    DatasetDriftMetric(),
                    DatasetMissingValuesMetric(),
                ]
            )

            try:
                logging.info("Running drift detection...")
                report.run(
                    reference_data=reference_data,
                    current_data=current_data,
                    column_mapping=column_mapping,
                )
                # Save HTML report
                report.save_html(self.config.drift_report_path)
            except Exception as e:
                logging.error(f"Evidently drift run failed: {e}")
                return {
                    "status": "error",
                    "message": f"evidently drift detection failed: {e}",
                }

            # Extract metrics
            drift_results = self._extract_drift_metrics(
                report, reference_data, current_data
            )

            # Save JSON metrics
            with open(self.config.drift_metrics_path, "w") as f:
                json.dump(drift_results, f, indent=2, default=str)

            logging.info(
                f"Drift detection completed. Drifted features: {drift_results['drifted_features_count']}/{drift_results['total_features']}"
            )
            return drift_results

        except Exception as e:
            logging.error(f"Drift detection failed: {e}")
            return {"status": "error", "message": str(e)}

    def _extract_drift_metrics(
        self, report: Report, reference_data: pd.DataFrame, current_data: pd.DataFrame
    ) -> dict[str, Any]:
        """Extract structured metrics from Evidently report."""
        # Get the raw metrics from report
        report_dict = report.as_dict()

        # Extract dataset-level drift
        dataset_drift = False
        drifted_features = []
        feature_drifts = {}

        for metric in report_dict.get("metrics", []):
            if metric.get("metric") == "DatasetDriftMetric":
                result = metric.get("result", {})
                dataset_drift = result.get("dataset_drift", False)
                drifted_features = result.get("drifted_features", [])
            elif metric.get("metric") == "ColumnDriftMetric":
                result = metric.get("result", {})
                col_name = metric.get("metric_args", {}).get("column_name", "unknown")
                feature_drifts[col_name] = {
                    "drift_detected": result.get("drift_detected", False),
                    "drift_score": result.get("drift_score", 0.0),
                    "stattest": result.get("stattest", "unknown"),
                    "stattest_threshold": result.get("stattest_threshold", 0.0),
                }

        # Calculate drift share
        total_features = len(reference_data.columns)
        drifted_count = len(drifted_features)
        drift_share = drifted_count / total_features if total_features > 0 else 0

        # Determine alert status
        alert = drift_share >= self.config.drift_threshold

        return {
            "status": "completed",
            "timestamp": datetime.now(tz=UTC).isoformat(),
            "dataset_drift": dataset_drift,
            "drift_share": round(drift_share, 4),
            "drift_threshold": self.config.drift_threshold,
            "alert": alert,
            "total_features": total_features,
            "drifted_features_count": drifted_count,
            "drifted_features": drifted_features,
            "feature_drifts": feature_drifts,
            "reference_samples": len(reference_data),
            "current_samples": len(current_data),
            "report_html": self.config.drift_report_path,
            "report_json": self.config.drift_metrics_path,
        }

    def check_and_alert(self) -> dict[str, Any]:
        """
        Main entry point: run drift detection and return alert status.
        Can be called from monitoring pipeline or scheduled job.
        """
        results = self.detect_drift()

        if results.get("status") == "completed" and results.get("alert"):
            logging.warning(
                f"⚠️ DATA DRIFT ALERT: {results['drift_share']:.1%} features drifted "
                f"(threshold: {self.config.drift_threshold:.1%})"
            )
            logging.warning(f"Drifted features: {results['drifted_features']}")

        return results


def create_drift_detection_step():
    """
    Factory function to create a drift detection step for DVC/pipeline integration.
    Returns a callable that can be used in DVC pipeline.
    """

    def run_drift_detection(
        reference_path: str | None = None, current_path: str | None = None
    ):
        detector = DataDriftDetector()

        if reference_path and os.path.exists(reference_path):
            ref_data = pd.read_parquet(reference_path)
            detector.save_reference_data(ref_data)

        if current_path and os.path.exists(current_path):
            curr_data = pd.read_parquet(current_path)
            detector.save_current_data(curr_data)

        return detector.check_and_alert()

    return run_drift_detection


def main() -> None:
    """CLI entry point for data drift detection (mlprojects-drift)."""
    import argparse

    parser = argparse.ArgumentParser(description="Run data drift detection")
    parser.add_argument("--reference", help="Path to reference data (parquet)")
    parser.add_argument("--current", help="Path to current data (parquet)")
    parser.add_argument("--threshold", type=float, default=0.3, help="Drift threshold")
    args = parser.parse_args()

    detector = DataDriftDetector(DriftDetectorConfig(drift_threshold=args.threshold))

    if args.reference:
        detector.save_reference_data(pd.read_parquet(args.reference))
    if args.current:
        detector.save_current_data(pd.read_parquet(args.current))

    results = detector.check_and_alert()
    print(json.dumps(results, indent=2))

    # Exit with error code if drift detected
    if results.get("alert"):
        sys.exit(1)


if __name__ == "__main__":
    main()
