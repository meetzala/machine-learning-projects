from setuptools import find_packages, setup
from typing import List
import io

HYPEN_E_DOT = "-e ."


def get_requirements(file_path: str) -> List[str]:
    requirements = []
    with open(file_path, encoding="utf-8-sig") as file_obj:  # utf-8-sig handles BOM
        requirements = file_obj.readlines()
        requirements = [req.strip() for req in requirements if req.strip() and not req.startswith("#")]
        if HYPEN_E_DOT in requirements:
            requirements.remove(HYPEN_E_DOT)
    return requirements


def get_long_description() -> str:
    try:
        with open("README.md", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return "Production-ready MLOps project template"


setup(
    name="mlprojects",
    version="1.0.0",
    author="Meet Zala",
    author_email="meetzala@example.com",
    description="Production-ready MLOps project template with DVC, MLflow, FastAPI, Prometheus, Grafana",
    long_description=get_long_description(),
    long_description_content_type="text/markdown",
    url="https://github.com/meetzala/machine-learning-projects",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.11",
    install_requires=get_requirements("requirements.txt"),
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "ruff>=0.1.0",
            "black>=23.0.0",
            "mypy>=1.7.0",
            "pre-commit>=3.5.0",
        ],
        "monitoring": [
            "evidently>=0.4.0",
            "prometheus-client>=0.19.0",
            "prometheus-fastapi-instrumentator>=0.7.0",
        ],
        "serving": [
            "fastapi>=0.104.0",
            "uvicorn[standard]>=0.24.0",
            "pydantic>=2.5.0",
            "pydantic-settings>=2.1.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    entry_points={
        "console_scripts": [
            "mlprojects-train=mlprojects.pipelines.training_pipeline:main",
            "mlprojects-serve=mlprojects.serving.api:main",
            "mlprojects-drift=mlprojects.components.data_drift_detector:main",
        ],
    },
)
