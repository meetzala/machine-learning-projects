import os
import sys
import json
import time
import logging
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST, REGISTRY
from prometheus_fastapi_instrumentator import Instrumentator

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from mlprojects.utils import load_object
from mlprojects.exception import CustomException

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus Metrics - only create if not already registered
def create_metric(metric_class, name, *args, **kwargs):
    """Create metric only if not already registered."""
    try:
        return metric_class(name, *args, **kwargs)
    except ValueError as e:
        if "Duplicated timeseries" in str(e):
            # Metric already exists, get it from registry
            for collector in REGISTRY._collector_to_names:
                if hasattr(collector, '_metrics'):
                    for metric_name, metric in collector._metrics.items():
                        if metric_name == name:
                            return metric
        raise

REQUEST_COUNT = create_metric(
    Counter,
    "http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"]
)
REQUEST_LATENCY = create_metric(
    Histogram,
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"]
)
PREDICTION_COUNT = create_metric(
    Counter,
    "predictions_total",
    "Total predictions made",
    ["model_version", "prediction"]
)
PREDICTION_LATENCY = create_metric(
    Histogram,
    "prediction_duration_seconds",
    "Model prediction latency in seconds",
    ["model_version"]
)
MODEL_LOAD_STATUS = create_metric(
    Gauge,
    "model_load_status",
    "Model load status (1=loaded, 0=failed)",
    ["model_version"]
)
ACTIVE_MODEL_VERSION = create_metric(
    Gauge,
    "active_model_version",
    "Currently active model version"
)


class ModelManager:
    """Manages model loading, versioning, and predictions."""

    def __init__(self, model_dir: str = "artifacts"):
        self.model_dir = model_dir
        self.model = None
        self.preprocessor = None
        self.model_version = "unknown"
        self.metadata = {}
        self._load_latest_model()

    def _load_latest_model(self) -> bool:
        """Load the latest model and preprocessor from artifacts directory."""
        try:
            model_path = os.path.join(self.model_dir, "model.pkl")
            preprocessor_path = os.path.join(self.model_dir, "preprocessor.pkl")
            metadata_path = os.path.join(self.model_dir, "model_report.json")

            if not os.path.exists(model_path):
                logger.warning(f"Model not found at {model_path}")
                MODEL_LOAD_STATUS.labels(model_version="none").set(0)
                return False

            self.model = joblib.load(model_path)

            if os.path.exists(preprocessor_path):
                self.preprocessor = joblib.load(preprocessor_path)

            if os.path.exists(metadata_path):
                with open(metadata_path, "r") as f:
                    self.metadata = json.load(f)
                self.model_version = self.metadata.get("best_model", "unknown")
            else:
                self.model_version = "unknown"

            MODEL_LOAD_STATUS.labels(model_version=self.model_version).set(1)
            ACTIVE_MODEL_VERSION.set(1)
            logger.info(f"Model loaded successfully: {self.model_version}")
            return True

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            MODEL_LOAD_STATUS.labels(model_version="error").set(0)
            return False

    def predict(self, features: np.ndarray) -> Dict[str, Any]:
        """Make predictions with timing and metrics."""
        start_time = time.time()

        try:
            if self.model is None:
                raise ValueError("Model not loaded")

            # Preprocess if preprocessor exists
            if self.preprocessor is not None:
                features = self.preprocessor.transform(features)

            predictions = self.model.predict(features)
            probabilities = None
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba(features).tolist()

            latency = time.time() - start_time

            # Update metrics
            PREDICTION_LATENCY.labels(model_version=self.model_version).observe(latency)
            for pred in predictions:
                PREDICTION_COUNT.labels(
                    model_version=self.model_version,
                    prediction=str(pred)
                ).inc()

            return {
                "predictions": predictions.tolist(),
                "probabilities": probabilities,
                "model_version": self.model_version,
                "latency_ms": round(latency * 1000, 2)
            }

        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise

    def health_check(self) -> Dict[str, Any]:
        """Health check endpoint data."""
        return {
            "status": "healthy" if self.model is not None else "unhealthy",
            "model_version": self.model_version,
            "model_loaded": self.model is not None,
            "metadata": self.metadata
        }


# Global model manager
model_manager = ModelManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    logger.info("Starting ML Model Serving API...")
    model_manager._load_latest_model()
    yield
    logger.info("Shutting down ML Model Serving API...")


app = FastAPI(
    title="ML Project Model Serving API",
    description="Production-ready model serving with monitoring",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus instrumentation - only once
instrumentator = Instrumentator(
    should_group_status_codes=False,
    should_ignore_untemplated=True,
    should_respect_env_var=True,
    should_instrument_requests_inprogress=True,
    excluded_handlers=["/metrics", "/health", "/ready"],
    inprogress_name="inprogress",
    inprogress_labels=True,
)
instrumentator.instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


# Request/Response Models
class PredictionRequest(BaseModel):
    features: List[List[float]] = Field(..., description="List of feature vectors")

    @validator("features")
    def validate_features(cls, v):
        if not v:
            raise ValueError("Features list cannot be empty")
        if not all(isinstance(row, list) for row in v):
            raise ValueError("Each feature vector must be a list")
        return v


class PredictionResponse(BaseModel):
    predictions: List[Any]
    probabilities: Optional[List[List[float]]] = None
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_loaded: bool
    metadata: Dict[str, Any]


# Middleware for request metrics
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    latency = time.time() - start_time

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code
    ).inc()
    REQUEST_LATENCY.labels(
        method=request.method,
        endpoint=request.url.path
    ).observe(latency)

    return response


# API Endpoints
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint for load balancers."""
    return model_manager.health_check()


@app.get("/ready", tags=["Health"])
async def readiness_check():
    """Readiness check - returns 200 if model is loaded."""
    if model_manager.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready", "model_version": model_manager.model_version}


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
async def predict(request: PredictionRequest):
    """Make predictions on input features."""
    try:
        features = np.array(request.features, dtype=np.float32)
        result = model_manager.predict(features)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/predict_single", response_model=PredictionResponse, tags=["Inference"])
async def predict_single(features: List[float]):
    """Convenience endpoint for single prediction."""
    return await predict(PredictionRequest(features=[features]))


@app.get("/model/info", tags=["Model"])
async def model_info():
    """Get detailed model information."""
    return {
        "model_version": model_manager.model_version,
        "model_type": type(model_manager.model).__name__ if model_manager.model else None,
        "metadata": model_manager.metadata,
        "features_expected": getattr(model_manager.preprocessor, "n_features_in_", None) if model_manager.preprocessor else None
    }


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


def main() -> None:
    """Entry point for running the API server directly (mlprojects-serve)."""
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "0.0.0.0"),
        port=int(os.getenv("API_PORT", 8000)),
        reload=os.getenv("ENVIRONMENT") == "development",
    )


if __name__ == "__main__":
    main()
