"""
REST API for fault diagnosis, serving a ``ModelBundle`` (scripts/train.py).

Inference matches training and evaluation exactly: the bundle's feature
extractor turns a raw signal into windows, the estimator gives window
probabilities, and they are combined by geometric mean
(``ModelBundle.predict_signal``).

Endpoints:
    GET  /health          liveness + whether a model is loaded
    GET  /info            model name, classes, axes, features, provenance
    POST /predict         one signal (one axis of one recording)
    POST /predict/batch   several independent signals
    POST /predict/recording  several axes of one recording, fused into one prediction
    GET  /drift           feature drift of recently served windows vs. training windows
    POST /drift/reset     clear the drift buffer

Status codes: 422 = malformed request (schema, NaN/inf, too long, bad axis
name); 400 = a well-formed signal the model cannot use (too short, constant,
axis the model was not trained on); 503 = no model loaded.

Run:
    python -m src.api.endpoints --model models/artifacts/<bundle>.joblib [--host 0.0.0.0 --port 8000]

The model's accuracy is limited by a class/session confound in the training
data (docs/experiments/model_selection.md): treat predictions on data from a
new session or machine as unvalidated.
"""

import argparse
import math
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from ..models.bundle import ModelBundle

MAX_SAMPLES = 100_000      # per signal; recordings in this dataset are <= 4,000 samples
MAX_BATCH = 32             # signals per batch request
DRIFT_BUFFER = 5_000       # recent windows kept for /drift
DRIFT_MIN_WINDOWS = 100    # below this, PSI/KS on served windows is too noisy to report
VALID_AXES = {"X", "Y", "Z"}


def create_app(
    model: Union[str, Path, ModelBundle, None] = None,
    max_samples: int = MAX_SAMPLES,
    max_batch: int = MAX_BATCH,
    drift_buffer: int = DRIFT_BUFFER,
    drift_min_windows: int = DRIFT_MIN_WINDOWS,
):
    """
    Build the FastAPI app.

    Args:
        model: a ModelBundle, or a path to one (loaded at startup). Defaults
            to the ``FAULT_MODEL_PATH`` environment variable.
    """
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.exceptions import RequestValidationError
        from fastapi.responses import JSONResponse
        from pydantic import BaseModel, Field, field_validator
    except ImportError as e:  # pragma: no cover
        raise ImportError("Install the API extras: pip install -e .[api]") from e

    model = model if model is not None else os.environ.get("FAULT_MODEL_PATH")
    state: Dict[str, Any] = {"bundle": None, "path": None, "error": None}
    buffer: deque = deque(maxlen=drift_buffer)
    lock = threading.Lock()

    # -- schemas -------------------------------------------------------------

    class SignalInput(BaseModel):
        signal: List[float] = Field(..., min_length=1, max_length=max_samples,
                                    description="1-D acceleration signal (m/s^2), sensor sampling rate")
        axis: Optional[str] = Field(None, description="Sensor axis X/Y/Z; checked against the model's axes")

        @field_validator("signal")
        @classmethod
        def _finite(cls, v):
            if not all(math.isfinite(x) for x in v):
                raise ValueError("signal contains NaN or infinite values")
            return v

        @field_validator("axis")
        @classmethod
        def _axis(cls, v):
            if v is not None and v.upper() not in VALID_AXES:
                raise ValueError(f"axis must be one of {sorted(VALID_AXES)}")
            return None if v is None else v.upper()

    class BatchInput(BaseModel):
        signals: List[SignalInput] = Field(..., min_length=1, max_length=max_batch)

    class Prediction(BaseModel):
        predicted_class: str
        confidence: float
        probabilities: Dict[str, float]
        uncertainty: float = Field(..., description="Normalised entropy of the distribution, 0..1")
        n_windows: int
        axis: Optional[str] = None
        processing_time_ms: float

    class BatchResponse(BaseModel):
        predictions: List[Prediction]
        total_processing_time_ms: float

    class RecordingPrediction(BaseModel):
        predicted_class: str
        confidence: float
        probabilities: Dict[str, float]
        uncertainty: float
        n_windows: int
        axes: List[Optional[str]]
        processing_time_ms: float

    class Health(BaseModel):
        status: str
        model_loaded: bool
        model_name: Optional[str] = None
        error: Optional[str] = None
        timestamp: str

    # -- lifecycle -----------------------------------------------------------

    def load(m):
        if isinstance(m, ModelBundle):
            state.update(bundle=m, path=None, error=None)
        elif m is not None:
            try:
                state.update(bundle=ModelBundle.load(m), path=str(m), error=None)
            except Exception as e:  # keep serving /health with the reason
                state.update(bundle=None, path=str(m), error=f"{type(e).__name__}: {e}")

    @asynccontextmanager
    async def lifespan(_app):
        load(model)
        yield

    app = FastAPI(
        title="Vibration Fault Diagnosis API",
        description="Machine condition (Ideal / Cracking / Offset_Pulley / Wear) from vibration signals.",
        version="0.2.0",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request, exc: RequestValidationError):
        # FastAPI's default handler echoes the offending input back. That fails
        # on NaN/inf (not valid JSON -> HTTP 500) and would return whole
        # signals in the error body, so only location, type and message are kept.
        errors = [{k: e[k] for k in ("loc", "type", "msg") if k in e} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    def bundle() -> ModelBundle:
        b = state["bundle"]
        if b is None:
            raise HTTPException(status_code=503, detail=state["error"] or "Model not loaded")
        return b

    def predict_one(b: ModelBundle, item: SignalInput, where: str = "") -> Prediction:
        t0 = time.perf_counter()
        try:
            Xw, pw = b.window_proba(np.asarray(item.signal, dtype=float), item.axis)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"{where}{e}") from None
        with lock:
            buffer.extend(Xw)
        return Prediction(**b.summarize(pw), axis=item.axis,
                          processing_time_ms=1000 * (time.perf_counter() - t0))

    # -- endpoints -----------------------------------------------------------
    # Plain ``def`` (not async): inference is CPU-bound, so FastAPI runs it in
    # its threadpool instead of blocking the event loop.

    @app.get("/health", response_model=Health)
    def health():
        b = state["bundle"]
        return Health(status="healthy" if b is not None else "unhealthy", model_loaded=b is not None,
                      model_name=None if b is None else b.model_name, error=state["error"],
                      timestamp=datetime.now().isoformat(timespec="seconds"))

    @app.get("/info")
    def info():
        b = bundle()
        md = b.metadata or {}
        cv = (md.get("cv") or {}).get("metrics") or {}
        return {
            "model_name": b.model_name,
            "estimator": type(b.estimator).__name__,
            "classes": b.classes,
            "axes": b.axes,
            "aggregation": b.aggregation,
            "n_features": len(b.feature_names),
            "feature_names": b.feature_names,
            "extractor_config": b.extractor_config,
            "min_signal_length": b.extractor().min_length,
            "max_signal_length": max_samples,
            "created": md.get("created"),
            "feature_cache": md.get("feature_cache"),
            "train_files": md.get("train_files"),
            "dev_cv_balanced_accuracy": {
                lvl: cv.get(f"{lvl}/balanced_accuracy/mean")
                for lvl in ("window->file", "recording (axes fused)")
            },
            "bundle_path": state["path"],
        }

    @app.post("/predict", response_model=Prediction)
    def predict(item: SignalInput):
        return predict_one(bundle(), item)

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(batch: BatchInput):
        b = bundle()
        t0 = time.perf_counter()
        preds = [predict_one(b, s, f"signals[{i}]: ") for i, s in enumerate(batch.signals)]
        return BatchResponse(predictions=preds, total_processing_time_ms=1000 * (time.perf_counter() - t0))

    @app.post("/predict/recording", response_model=RecordingPrediction)
    def predict_recording(batch: BatchInput):
        """All axes of ONE recording; their windows are pooled into one prediction."""
        b = bundle()
        t0 = time.perf_counter()
        axes = [s.axis for s in batch.signals]
        named = [a for a in axes if a is not None]
        if len(named) != len(set(named)):
            raise HTTPException(status_code=400, detail=f"Duplicate axes in one recording: {named}")
        pws = []
        for i, s in enumerate(batch.signals):
            try:
                Xw, pw = b.window_proba(np.asarray(s.signal, dtype=float), s.axis)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=f"signals[{i}]: {e}") from None
            with lock:
                buffer.extend(Xw)
            pws.append(pw)
        return RecordingPrediction(**b.summarize(np.vstack(pws)), axes=axes,
                                   processing_time_ms=1000 * (time.perf_counter() - t0))

    @app.get("/drift")
    def drift(top: int = 10):
        """
        PSI / KS of the most recent served windows against the training windows.
        Meaningful only over many windows; mixed axes and conditions in the
        buffer also shift the distribution, so read it as a trend indicator.
        """
        b = bundle()
        if b.drift_monitor is None:
            raise HTTPException(status_code=404, detail="Bundle has no drift monitor")
        with lock:
            X = np.asarray(list(buffer))
        n = len(X)
        if n < drift_min_windows:
            return {"status": "insufficient_data", "n_windows": n, "min_windows": drift_min_windows}
        summary = b.drift_monitor.get_drift_summary(X)
        thr = b.drift_monitor.psi_threshold
        ranked = sorted(summary.items(), key=lambda kv: kv[1]["psi"], reverse=True)
        n_drift = sum(v["psi"] >= thr for v in summary.values())
        return {
            "status": "drift" if n_drift else "ok",
            "n_windows": n,
            "psi_threshold": thr,
            "n_features_drifting": int(n_drift),
            "n_features": len(summary),
            "top_features": [
                {"feature": k, **{m: float(v[m]) for m in ("psi", "ks_pvalue", "mean_shift", "std_ratio")}}
                for k, v in ranked[:max(0, top)]
            ],
        }

    @app.post("/drift/reset")
    def drift_reset():
        with lock:
            n = len(buffer)
            buffer.clear()
        return {"cleared_windows": n}

    return app


def run_server(model_path: str, host: str = "127.0.0.1", port: int = 8000) -> None:
    try:
        import uvicorn
    except ImportError as e:  # pragma: no cover
        raise ImportError("uvicorn not installed: pip install -e .[api]") from e
    uvicorn.run(create_app(model_path), host=host, port=port)


def main() -> None:
    ap = argparse.ArgumentParser(description="Serve a ModelBundle over HTTP")
    ap.add_argument("--model", default=os.environ.get("FAULT_MODEL_PATH"),
                    help="Path to a bundle from scripts/train.py (or set FAULT_MODEL_PATH)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if not args.model:
        ap.error("--model is required (or set FAULT_MODEL_PATH)")
    if not Path(args.model).exists():
        ap.error(f"bundle not found: {args.model}")
    run_server(args.model, args.host, args.port)


if __name__ == "__main__":
    main()
