import json
import logging
import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from mlprojects.exception import CustomException
from mlprojects.logger import logging
from mlprojects.utils import save_object


@dataclass
class DataTransformationConfig:
    numerical_features: list[str] = None  # Auto-detect if None
    categorical_features: list[str] = None  # Auto-detect if None
    target_column: str = "target"
    scaling_method: str = "standard"  # standard, minmax, robust
    encoding_method: str = "onehot"  # onehot, label
    handle_imbalance: bool = True
    sampling_strategy: str = "auto"  # auto, smote, undersample, none
    preprocessor_path: str = os.path.join("artifacts", "preprocessor.pkl")
    train_array_path: str = os.path.join("artifacts", "train_array.npy")
    test_array_path: str = os.path.join("artifacts", "test_array.npy")
    metadata_path: str = os.path.join("artifacts", "transformation_metadata.json")


class DataTransformation:
    def __init__(self, config: DataTransformationConfig = None):
        self.config = config or DataTransformationConfig()
        self.preprocessor = None

    def initiate_data_transformation(
        self, train_path: str, test_path: str
    ) -> tuple[str, str, str]:
        """
        Transform train and test data, save preprocessor and arrays.
        Returns paths to train_array.npy, test_array.npy, preprocessor.pkl
        """
        try:
            logging.info("Starting data transformation...")

            # Load data
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            # Identify features and target
            target_col = self.config.target_column
            if target_col not in train_df.columns:
                # Try common target column names
                for col in ["target", "label", "y", "class"]:
                    if col in train_df.columns:
                        target_col = col
                        break

            X_train = train_df.drop(columns=[target_col])
            y_train = train_df[target_col]
            X_test = test_df.drop(columns=[target_col])
            y_test = test_df[target_col]

            # Auto-detect feature types if not specified (None or empty list)
            if (
                not self.config.numerical_features
                or not self.config.categorical_features
            ):
                self._detect_feature_types(X_train)

            # Build preprocessor
            self.preprocessor = self._build_preprocessor()

            # Fit on train, transform both
            logging.info("Fitting preprocessor on training data...")
            X_train_transformed = self.preprocessor.fit_transform(X_train)
            X_test_transformed = self.preprocessor.transform(X_test)

            # Handle class imbalance
            if self.config.handle_imbalance and self.config.sampling_strategy != "none":
                X_train_transformed, y_train = self._handle_imbalance(
                    X_train_transformed, y_train
                )

            # Combine features and target for saving
            train_array = np.c_[X_train_transformed, y_train.values]
            test_array = np.c_[X_test_transformed, y_test.values]

            # Save arrays
            os.makedirs(os.path.dirname(self.config.train_array_path), exist_ok=True)
            np.save(self.config.train_array_path, train_array)
            np.save(self.config.test_array_path, test_array)

            # Save preprocessor
            save_object(self.config.preprocessor_path, self.preprocessor)

            # Save metadata
            metadata = {
                "numerical_features": self.config.numerical_features,
                "categorical_features": self.config.categorical_features,
                "target_column": target_col,
                "scaling_method": self.config.scaling_method,
                "encoding_method": self.config.encoding_method,
                "handle_imbalance": self.config.handle_imbalance,
                "sampling_strategy": self.config.sampling_strategy,
                "train_shape": train_array.shape,
                "test_shape": test_array.shape,
                "feature_names_out": self._get_feature_names_out(),
            }
            os.makedirs(os.path.dirname(self.config.metadata_path), exist_ok=True)
            with open(self.config.metadata_path, "w") as f:
                json.dump(metadata, f, indent=2, default=str)

            logging.info("Data transformation completed.")
            logging.info(
                f"Train array: {self.config.train_array_path} {train_array.shape}"
            )
            logging.info(
                f"Test array: {self.config.test_array_path} {test_array.shape}"
            )
            logging.info(f"Preprocessor: {self.config.preprocessor_path}")

            return (
                self.config.train_array_path,
                self.config.test_array_path,
                self.config.preprocessor_path,
            )

        except Exception as e:
            raise CustomException(e, sys)

    def _detect_feature_types(self, df: pd.DataFrame):
        """Auto-detect numerical and categorical features."""
        numerical = []
        categorical = []

        for col in df.columns:
            if df[col].dtype in ["int64", "float64", "int32", "float32"]:
                # Check if it's actually categorical (low cardinality)
                if df[col].nunique() <= 10 and df[col].nunique() / len(df) < 0.05:
                    categorical.append(col)
                else:
                    numerical.append(col)
            else:
                categorical.append(col)

        self.config.numerical_features = numerical
        self.config.categorical_features = categorical

        logging.info(
            f"Detected {len(numerical)} numerical, {len(categorical)} categorical features"
        )

    def _build_preprocessor(self) -> ColumnTransformer:
        """Build the preprocessing pipeline."""
        transformers = []

        # Numerical pipeline
        if self.config.numerical_features:
            if self.config.scaling_method == "standard":
                scaler = StandardScaler()
            elif self.config.scaling_method == "minmax":
                scaler = MinMaxScaler()
            elif self.config.scaling_method == "robust":
                scaler = RobustScaler()
            else:
                scaler = StandardScaler()

            num_pipeline = Pipeline(
                [("imputer", SimpleImputer(strategy="median")), ("scaler", scaler)]
            )
            transformers.append(("num", num_pipeline, self.config.numerical_features))

        # Categorical pipeline
        if self.config.categorical_features:
            if self.config.encoding_method == "onehot":
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            else:
                encoder = LabelEncoder()  # Note: LabelEncoder needs special handling

            cat_pipeline = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", encoder),
                ]
            )
            transformers.append(("cat", cat_pipeline, self.config.categorical_features))

        preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder="drop",  # Drop unspecified columns
            verbose_feature_names_out=False,
        )

        return preprocessor

    def _handle_imbalance(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Apply sampling strategy for class imbalance."""
        strategy = self.config.sampling_strategy

        if strategy == "smote" or (strategy == "auto" and self._is_imbalanced(y)):
            logging.info("Applying SMOTE oversampling...")
            sampler = SMOTE(
                random_state=42, k_neighbors=min(5, min(np.bincount(y)) - 1)
            )
        elif strategy == "undersample":
            logging.info("Applying random undersampling...")
            sampler = RandomUnderSampler(random_state=42)
        else:
            logging.info("No sampling applied.")
            return X, y

        try:
            X_resampled, y_resampled = sampler.fit_resample(X, y)
            logging.info(f"Resampled: {X.shape} -> {X_resampled.shape}")
            return X_resampled, y_resampled
        except Exception as e:
            logging.warning(f"Sampling failed: {e}. Returning original data.")
            return X, y

    def _is_imbalanced(self, y: np.ndarray, threshold: float = 0.1) -> bool:
        """Check if classes are imbalanced."""
        class_counts = np.bincount(y)
        minority_ratio = class_counts.min() / class_counts.max()
        return minority_ratio < threshold

    def _get_feature_names_out(self) -> list[str]:
        """Get feature names after transformation."""
        if self.preprocessor is None:
            return []

        try:
            return self.preprocessor.get_feature_names_out().tolist()
        except Exception:
            # Fallback
            n_features = (
                len(self.config.numerical_features)
                + sum(
                    len(cats)
                    for cats in self.preprocessor.named_transformers_["cat"]
                    .named_steps["encoder"]
                    .categories_
                )
                if "cat" in self.preprocessor.named_transformers_
                else 0
            )
            return [f"feature_{i}" for i in range(n_features)]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    config = DataTransformationConfig()
    transformer = DataTransformation(config)
    # Create dummy data for testing
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(np.random.randn(100, 5), columns=[f"f{i}" for i in range(5)])
    df["target"] = np.random.randint(0, 2, 100)
    df.to_csv("artifacts/train.csv", index=False)
    df.to_csv("artifacts/test.csv", index=False)
    train_arr, test_arr, prep = transformer.initiate_data_transformation(
        "artifacts/train.csv", "artifacts/test.csv"
    )
    print(f"Train: {train_arr}, Test: {test_arr}, Preprocessor: {prep}")
