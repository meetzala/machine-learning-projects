"""DVC stage: data transformation."""

import logging

from mlprojects.components.data_transformation import DataTransformation
from mlprojects.logger import logging


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    transformer = DataTransformation()
    transformer.initiate_data_transformation(
        "artifacts/train.csv", "artifacts/test.csv"
    )
    logging.info("Data transformation stage complete")


if __name__ == "__main__":
    main()
