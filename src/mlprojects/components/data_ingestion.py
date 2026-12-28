import logging
import os
import sys
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from mlprojects.exception import CustomException
from mlprojects.logger import logging


@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join("artifacts", "raw_data.csv")
    train_data_path: str = os.path.join("artifacts", "train.csv")
    test_data_path: str = os.path.join("artifacts", "test.csv")
    source_url: str = ""
    test_size: float = 0.2
    random_state: int = 42
    target_column: str = "target"


class DataIngestion:
    def __init__(self, config: DataIngestionConfig = None):
        self.config = config or DataIngestionConfig()

    def initiate_data_ingestion(self) -> tuple[str, str]:
        """
        Download/load data, split into train/test, save to artifacts.
        Returns paths to train and test CSV files.
        """
        try:
            logging.info("Starting data ingestion...")

            # Create artifacts directory
            os.makedirs(os.path.dirname(self.config.raw_data_path), exist_ok=True)

            # Load data from source
            if self.config.source_url and self.config.source_url.startswith("http"):
                try:
                    logging.info(f"Downloading data from {self.config.source_url}")
                    df = pd.read_csv(self.config.source_url)
                except Exception as download_error:
                    logging.warning(
                        f"Failed to download from {self.config.source_url}: {download_error}. Falling back to synthetic data."
                    )
                    df = self._generate_synthetic_data()
            elif os.path.exists("data/raw_data.csv"):
                logging.info("Loading data from local data/raw_data.csv")
                df = pd.read_csv("data/raw_data.csv")
            else:
                # Generate synthetic data for demo
                logging.warning(
                    "No data source found. Generating synthetic classification data..."
                )
                df = self._generate_synthetic_data()

            # Save raw data
            df.to_csv(self.config.raw_data_path, index=False)
            logging.info(
                f"Raw data saved: {self.config.raw_data_path} ({df.shape[0]} rows, {df.shape[1]} cols)"
            )

            # Train/test split
            train_df, test_df = train_test_split(
                df,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=(
                    df[self.config.target_column]
                    if self.config.target_column in df.columns
                    else None
                ),
            )

            # Save split data
            train_df.to_csv(self.config.train_data_path, index=False)
            test_df.to_csv(self.config.test_data_path, index=False)

            logging.info(
                f"Train data: {self.config.train_data_path} ({train_df.shape[0]} rows)"
            )
            logging.info(
                f"Test data: {self.config.test_data_path} ({test_df.shape[0]} rows)"
            )

            return self.config.train_data_path, self.config.test_data_path

        except Exception as e:
            raise CustomException(e, sys)

    def _generate_synthetic_data(
        self, n_samples: int = 10000, n_features: int = 20
    ) -> pd.DataFrame:
        """Generate synthetic classification data for demo purposes."""
        from sklearn.datasets import make_classification

        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=12,
            n_redundant=4,
            n_repeated=2,
            n_classes=2,
            class_sep=1.5,
            random_state=42,
        )

        feature_names = [f"feature_{i}" for i in range(n_features)]
        df = pd.DataFrame(X, columns=feature_names)
        df["target"] = y

        return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    config = DataIngestionConfig()
    ingestion = DataIngestion(config)
    train_path, test_path = ingestion.initiate_data_ingestion()
    print(f"Train: {train_path}, Test: {test_path}")
