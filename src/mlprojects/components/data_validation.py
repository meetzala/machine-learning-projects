import json
import logging
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlprojects.exception import CustomException
from mlprojects.logger import logging


@dataclass
class DataValidationConfig:
    missing_threshold: float = 0.5  # Drop columns with >50% missing
    correlation_threshold: float = 0.95  # Flag highly correlated features
    drift_threshold: float = 0.3  # For future drift detection
    generate_report: bool = True
    report_path: str = os.path.join("artifacts", "validation_report.html")
    metrics_path: str = os.path.join("artifacts", "validation_metrics.json")


class DataValidation:
    def __init__(self, config: DataValidationConfig = None):
        self.config = config or DataValidationConfig()

    def initiate_data_validation(self, train_path: str, test_path: str) -> bool:
        """
        Validate training and test data.
        Returns True if validation passes, False otherwise.
        """
        try:
            logging.info("Starting data validation...")

            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            validation_results = {
                "train_shape": train_df.shape,
                "test_shape": test_df.shape,
                "checks": {},
            }

            all_passed = True

            # Check 1: Missing values
            missing_result = self._check_missing_values(train_df, test_df)
            validation_results["checks"]["missing_values"] = missing_result
            if not missing_result["passed"]:
                all_passed = False

            # Check 2: Data types consistency
            dtype_result = self._check_dtype_consistency(train_df, test_df)
            validation_results["checks"]["dtype_consistency"] = dtype_result
            if not dtype_result["passed"]:
                all_passed = False

            # Check 3: Target distribution
            target_result = self._check_target_distribution(train_df, test_df)
            validation_results["checks"]["target_distribution"] = target_result
            if not target_result["passed"]:
                all_passed = False

            # Check 4: High correlation
            corr_result = self._check_high_correlation(train_df)
            validation_results["checks"]["high_correlation"] = corr_result
            # Correlation is warning, not failure

            # Check 5: Duplicate rows
            dup_result = self._check_duplicates(train_df, test_df)
            validation_results["checks"]["duplicates"] = dup_result
            if not dup_result["passed"]:
                all_passed = False

            # Check 6: Constant/quasi-constant features
            const_result = self._check_constant_features(train_df)
            validation_results["checks"]["constant_features"] = const_result
            if not const_result["passed"]:
                all_passed = False

            # Save metrics
            os.makedirs(os.path.dirname(self.config.metrics_path), exist_ok=True)
            with open(self.config.metrics_path, "w") as f:
                json.dump(validation_results, f, indent=2, default=str)

            # Generate HTML report
            if self.config.generate_report:
                self._generate_html_report(validation_results)

            logging.info(f"Data validation {'PASSED' if all_passed else 'FAILED'}")
            return all_passed

        except Exception as e:
            raise CustomException(e, sys)

    def _check_missing_values(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> dict:
        """Check for missing values above threshold."""
        train_missing = train_df.isnull().mean()
        test_missing = test_df.isnull().mean()

        train_high = train_missing[
            train_missing > self.config.missing_threshold
        ].index.tolist()
        test_high = test_missing[
            test_missing > self.config.missing_threshold
        ].index.tolist()

        return {
            "passed": len(train_high) == 0 and len(test_high) == 0,
            "train_high_missing": train_high,
            "test_high_missing": test_high,
            "threshold": self.config.missing_threshold,
        }

    def _check_dtype_consistency(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> dict:
        """Check that train and test have same dtypes for common columns."""
        common_cols = set(train_df.columns) & set(test_df.columns)
        dtype_mismatches = []

        for col in common_cols:
            if train_df[col].dtype != test_df[col].dtype:
                dtype_mismatches.append(
                    {
                        "column": col,
                        "train_dtype": str(train_df[col].dtype),
                        "test_dtype": str(test_df[col].dtype),
                    }
                )

        return {"passed": len(dtype_mismatches) == 0, "mismatches": dtype_mismatches}

    def _check_target_distribution(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> dict:
        """Check target column exists and has similar distribution."""
        target_cols = [
            c for c in train_df.columns if "target" in c.lower() or "label" in c.lower()
        ]

        if not target_cols:
            return {
                "passed": False,
                "message": "No target column found (looking for 'target' or 'label')",
            }

        target_col = target_cols[0]

        if target_col not in test_df.columns:
            return {
                "passed": False,
                "message": f"Target column '{target_col}' missing in test data",
            }

        train_dist = train_df[target_col].value_counts(normalize=True).sort_index()
        test_dist = test_df[target_col].value_counts(normalize=True).sort_index()

        # Check all classes present in both
        missing_in_test = set(train_dist.index) - set(test_dist.index)
        missing_in_train = set(test_dist.index) - set(train_dist.index)

        return {
            "passed": len(missing_in_test) == 0 and len(missing_in_train) == 0,
            "target_column": target_col,
            "train_distribution": train_dist.to_dict(),
            "test_distribution": test_dist.to_dict(),
            "missing_in_test": list(missing_in_test),
            "missing_in_train": list(missing_in_train),
        }

    def _check_high_correlation(self, train_df: pd.DataFrame) -> dict:
        """Find highly correlated feature pairs."""
        numeric_cols = train_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return {"passed": True, "message": "Insufficient numeric columns"}

        corr_matrix = train_df[numeric_cols].corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        high_corr_pairs = []
        for col in upper.columns:
            high_corr = upper[col][
                upper[col] > self.config.correlation_threshold
            ].index.tolist()
            for other in high_corr:
                high_corr_pairs.append(
                    {
                        "feature_1": col,
                        "feature_2": other,
                        "correlation": round(corr_matrix.loc[col, other], 4),
                    }
                )

        return {
            "passed": True,  # Warning only
            "threshold": self.config.correlation_threshold,
            "high_correlation_pairs": high_corr_pairs,
        }

    def _check_duplicates(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
        """Check for duplicate rows."""
        train_dups = train_df.duplicated().sum()
        test_dups = test_df.duplicated().sum()

        # Check overlap between train and test
        if len(train_df.columns) == len(test_df.columns):
            overlap = pd.merge(train_df, test_df, how="inner").shape[0]
        else:
            overlap = 0

        return {
            "passed": train_dups == 0 and test_dups == 0 and overlap == 0,
            "train_duplicates": int(train_dups),
            "test_duplicates": int(test_dups),
            "train_test_overlap": int(overlap),
        }

    def _check_constant_features(self, train_df: pd.DataFrame) -> dict:
        """Check for constant or near-constant features."""
        constant_features = []
        quasi_constant = []

        for col in train_df.columns:
            if train_df[col].dtype in ["object", "category"]:
                # For categorical: check if one value dominates
                value_counts = train_df[col].value_counts(normalize=True)
                if value_counts.iloc[0] > 0.99:
                    quasi_constant.append(col)
                elif value_counts.iloc[0] == 1.0:
                    constant_features.append(col)
            else:
                # For numeric: check variance
                if train_df[col].nunique() == 1:
                    constant_features.append(col)
                elif train_df[col].var() < 1e-10:
                    quasi_constant.append(col)

        return {
            "passed": len(constant_features) == 0,
            "constant_features": constant_features,
            "quasi_constant_features": quasi_constant,
            "message": f"Found {len(constant_features)} constant, {len(quasi_constant)} quasi-constant features",
        }

    def _generate_html_report(self, results: dict):
        """Generate HTML validation report."""
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Data Validation Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
        h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .pass {{ color: #4CAF50; font-weight: bold; }}
        .fail {{ color: #f44336; font-weight: bold; }}
        .warn {{ color: #ff9800; font-weight: bold; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
        .metric {{ background: #f8f9fa; padding: 15px; border-radius: 5px; margin: 10px 0; }}
    </style>
</head>
<body>
    <h1>📊 Data Validation Report</h1>
    <div class="metric">
        <strong>Train Shape:</strong> {results['train_shape']} |
        <strong>Test Shape:</strong> {results['test_shape']} |
        <strong>Overall:</strong> <span class="{'pass' if all(c.get('passed', True) for c in results['checks'].values()) else 'fail'}">{
            'PASSED' if all(c.get('passed', True) for c in results['checks'].values()) else 'FAILED'
        }</span>
    </div>
"""

        for check_name, check_result in results["checks"].items():
            status = "pass" if check_result.get("passed", True) else "fail"
            html += f"""
    <h2>{check_name.replace('_', ' ').title()} <span class="{status}">[{status.upper()}]</span></h2>
    <pre>{json.dumps(check_result, indent=2)}</pre>
"""

        html += """
</body>
</html>
"""

        with open(self.config.report_path, "w") as f:
            f.write(html)

        logging.info(f"Validation report saved to {self.config.report_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    config = DataValidationConfig()
    validator = DataValidation(config)
    # Create dummy data for testing
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(np.random.randn(100, 5), columns=[f"f{i}" for i in range(5)])
    df["target"] = np.random.randint(0, 2, 100)
    df.to_csv("artifacts/train.csv", index=False)
    df.to_csv("artifacts/test.csv", index=False)
    result = validator.initiate_data_validation(
        "artifacts/train.csv", "artifacts/test.csv"
    )
    print(f"Validation passed: {result}")
