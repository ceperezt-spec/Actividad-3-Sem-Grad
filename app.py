"""
API de inferencia – Iris Classification (FastAPI + MLflow)
Semana 3/4 · Seminario de Grado A2 · Cesar Andres Perez Tierradentro

Variables de entorno:
  RUN_ID               (obligatoria para predecir) Run de MLflow donde está el modelo
  MLFLOW_TRACKING_URI  por defecto sqlite:///mlflow.db (en Docker: http://mlflow:5000)
  MODEL_ARTIFACT_PATH  por defecto "iris_model"

Ejecución local:  uvicorn app:app --reload      → http://127.0.0.1:8000/docs
"""
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

# --------------------------------------------------------------------------
# Contrato de datos (misma fuente que data_validation.py: data_contract.json)
# --------------------------------------------------------------------------
CONTRACT = json.loads(Path(__file__).with_name("data_contract.json").read_text(encoding="utf-8"))
FIELDS = CONTRACT["input_schema"]["fields"]
FEATURES = list(FIELDS.keys())
LABELS = {int(k): v for k, v in CONTRACT["output_schema"]["prediction"]["labels"].items()}

RUN_ID = os.getenv("RUN_ID", "").strip()
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
ARTIFACT_PATH = os.getenv("MODEL_ARTIFACT_PATH", "iris_model")


def _field(name: str):
    r = FIELDS[name]
    return Field(..., ge=r["min"], le=r["max"], allow_inf_nan=False, description=r["description"])


class IrisInput(BaseModel):
    """Entrada de inferencia. Valida estrictamente el contrato: tipos, nulos, rangos y campos extra."""
    model_config = ConfigDict(
        extra="forbid",   # rechaza campos no definidos en el contrato
        strict=True,      # no convierte "5.1" (str) a float
        json_schema_extra={"example": CONTRACT["examples"]["valid_input"]},
    )
    sepal_length_cm: float = _field("sepal_length_cm")
    sepal_width_cm: float = _field("sepal_width_cm")
    petal_length_cm: float = _field("petal_length_cm")
    petal_width_cm: float = _field("petal_width_cm")


class PredictionResponse(BaseModel):
    prediction: str
    class_id: int
    probabilities: dict[str, float]
    model_run_id: str
    model_version: str
    request_id: str
    latency_ms: float


# --------------------------------------------------------------------------
# Logs estructurados (una línea JSON por evento, a stdout → `docker compose logs`)
# --------------------------------------------------------------------------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload, ensure_ascii=False)


logger = logging.getLogger("mlops.api")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(JsonFormatter())
    logger.addHandler(_h)


def log(event: str, level=logging.INFO, **fields):
    logger.log(level, event, extra={"fields": fields})


# --------------------------------------------------------------------------
# Carga del modelo desde MLflow por RUN_ID
# --------------------------------------------------------------------------
def load_model_from_mlflow():
    if not RUN_ID:
        raise RuntimeError("Variable RUN_ID no definida")
    mlflow.set_tracking_uri(TRACKING_URI)
    model = mlflow.sklearn.load_model(f"runs:/{RUN_ID}/{ARTIFACT_PATH}")
    run = MlflowClient().get_run(RUN_ID)
    experiment = MlflowClient().get_experiment(run.info.experiment_id)
    info = {
        "run_id": RUN_ID,
        "model_version": f"iris_rf_{RUN_ID[:8]}",
        "accuracy": run.data.metrics.get("accuracy"),
        "training_date": datetime.fromtimestamp(run.info.start_time / 1000, tz=timezone.utc).isoformat(),
        "metrics": run.data.metrics,
        "params": run.data.params,
        "experiment": experiment.name,
        "mlflow_tracking_uri": TRACKING_URI,
        "mlflow_version": mlflow.__version__,
        "contract_version": CONTRACT["version"],
    }
    return model, info


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.info, app.state.error = None, None, None
    app.state.started = time.time()
    for attempt in range(1, 4):
        try:
            app.state.model, app.state.info = load_model_from_mlflow()
            log("model_loaded", run_id=RUN_ID, model_version=app.state.info["model_version"],
                accuracy=app.state.info["accuracy"], tracking_uri=TRACKING_URI)
            break
        except Exception as exc:  # la API arranca igual; /health indica "degraded"
            app.state.error = f"{type(exc).__name__}: {exc}"
            log("model_load_failed", logging.ERROR, attempt=attempt, run_id=RUN_ID, error=app.state.error)
            time.sleep(2)
    yield


app = FastAPI(
    title="Iris Classification API",
    description="Inferencia del modelo RandomForest registrado en MLflow. Entrada validada con el contrato de datos v"
    + CONTRACT["version"],
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    log("validation_error", logging.WARNING, path=request.url.path, errors=exc.errors().__len__(),
        detail=[f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in exc.errors()])
    return await request_validation_exception_handler(request, exc)


def _require_model(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, detail=f"Modelo no cargado. Defina RUN_ID válido. Error: {request.app.state.error}")


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------
@app.get("/health", summary="Estado de la aplicación")
def health(request: Request):
    s = request.app.state
    return {
        "status": "online" if s.model is not None else "degraded",
        "model_loaded": s.model is not None,
        "model_version": s.info["model_version"] if s.info else None,
        "uptime_seconds": round(time.time() - s.started, 1),
        "error": s.error if s.model is None else None,
    }


@app.post("/predict", response_model=PredictionResponse, summary="Predicción de especie Iris")
def predict(data: IrisInput, request: Request):
    _require_model(request)
    t0 = time.perf_counter()
    s = request.app.state
    x = [[getattr(data, f) for f in FEATURES]]
    class_id = int(s.model.predict(x)[0])
    proba = s.model.predict_proba(x)[0]
    latency = round((time.perf_counter() - t0) * 1000, 3)
    request_id = str(uuid.uuid4())
    result = {
        "prediction": LABELS[class_id],
        "class_id": class_id,
        "probabilities": {LABELS[int(c)]: round(float(p), 4) for c, p in zip(s.model.classes_, proba)},
        "model_run_id": s.info["run_id"],
        "model_version": s.info["model_version"],
        "request_id": request_id,
        "latency_ms": latency,
    }
    log("prediction", request_id=request_id, model_version=s.info["model_version"], model_run_id=s.info["run_id"],
        input=data.model_dump(), prediction=result["prediction"], class_id=class_id, latency_ms=latency)
    return result


@app.get("/model-info", summary="Metadatos del modelo en producción")
def model_info(request: Request):
    _require_model(request)
    info = request.app.state.info
    log("model_info_requested", model_version=info["model_version"], run_id=info["run_id"])
    return info
