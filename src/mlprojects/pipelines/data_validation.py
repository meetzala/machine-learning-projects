"""DVC stage: data validation."""

import json
import logging
import os
import sys

from mlprojects.components.data_validation import DataValidation
from mlprojects.logger import logging


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    validator = DataValidation()
    passed = validator.initiate_data_validation(
        "artifacts/train.csv", "artifacts/test.csv"
    )

    status = {"validation_passed": passed}
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/validation_status.json", "w") as f:
        json.dump(status, f, indent=2)

    if not passed:
        logging.error("Data validation failed")
        sys.exit(1)
    logging.info("Data validation stage complete")


if __name__ == "__main__":
    main()
