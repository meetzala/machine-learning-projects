"""DVC stage: data ingestion."""

import json
import logging
import os

from mlprojects.components.data_ingestion import DataIngestion
from mlprojects.config.configuration import ConfigurationManager
from mlprojects.logger import logging


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    config_manager = ConfigurationManager()
    ingestion_config = config_manager.get_data_ingestion_config()
    ingestion = DataIngestion(config=ingestion_config)
    train_path, test_path = ingestion.initiate_data_ingestion()

    metadata = {
        "raw_data_path": ingestion_config.raw_data_path,
        "train_data_path": train_path,
        "test_data_path": test_path,
    }
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/ingestion_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logging.info(f"Data ingestion stage complete: train={train_path}, test={test_path}")


if __name__ == "__main__":
    main()
