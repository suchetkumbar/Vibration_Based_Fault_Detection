"""
FastAPI Endpoints for Fault Diagnosis

REST API for production deployment.

Endpoints:
- POST /predict: Single signal diagnosis
- POST /predict/batch: Batch diagnosis
- GET /health: Model health check
- GET /info: Model information
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

# Lazy import to avoid requiring FastAPI for non-API usage
def create_app(model_path: str, feature_config: Dict[str, Any]):
    """
    Create FastAPI application for fault diagnosis.
    
    Args:
        model_path: Path to trained model
        feature_config: Feature extraction configuration
        
    Returns:
        FastAPI application instance
    """
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError:
        raise ImportError(
            "FastAPI not installed. Install with: pip install fastapi uvicorn"
        )
    
    import numpy as np
    import joblib
    
    # Pydantic models for request/response
    class SignalInput(BaseModel):
        """Input schema for single signal prediction."""
        signal: List[float]
        axis: str = "X"
        
    class BatchInput(BaseModel):
        """Input schema for batch prediction."""
        signals: List[List[float]]
        axes: Optional[List[str]] = None
        
    class PredictionResponse(BaseModel):
        """Response schema for prediction."""
        predicted_class: str
        confidence: float
        class_probabilities: Dict[str, float]
        features_used: int
        processing_time_ms: float
        
    class BatchResponse(BaseModel):
        """Response schema for batch prediction."""
        predictions: List[PredictionResponse]
        total_processing_time_ms: float
        
    class HealthResponse(BaseModel):
        """Response for health check."""
        status: str
        model_loaded: bool
        timestamp: str
        
    class ModelInfoResponse(BaseModel):
        """Response for model information."""
        model_type: str
        n_features: int
        classes: List[str]
        feature_config: Dict[str, Any]
    
    # Create app
    app = FastAPI(
        title="Vibration Fault Diagnosis API",
        description="Production API for machine health diagnosis from vibration signals",
        version="1.0.0",
    )
    
    # Load model and feature extractor
    model = None
    feature_extractor = None
    
    @app.on_event("startup")
    async def load_model():
        nonlocal model, feature_extractor
        
        # Load model
        model = joblib.load(model_path)
        
        # Initialize feature extractor
        from ..features import FeatureExtractor
        feature_extractor = FeatureExtractor(**feature_config)
    
    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Check API and model health."""
        return HealthResponse(
            status="healthy" if model is not None else "unhealthy",
            model_loaded=model is not None,
            timestamp=datetime.now().isoformat(),
        )
    
    @app.get("/info", response_model=ModelInfoResponse)
    async def model_info():
        """Get model information."""
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        return ModelInfoResponse(
            model_type=type(model).__name__,
            n_features=len(model.feature_names_) if hasattr(model, 'feature_names_') else 0,
            classes=list(model.classes_) if hasattr(model, 'classes_') else [],
            feature_config=feature_config,
        )
    
    @app.post("/predict", response_model=PredictionResponse)
    async def predict(input_data: SignalInput):
        """
        Diagnose fault from vibration signal.
        
        Expects a 1D acceleration signal (m/s²).
        Returns predicted fault class with confidence.
        """
        if model is None or feature_extractor is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        import time
        start_time = time.time()
        
        # Convert to numpy
        signal = np.array(input_data.signal)
        
        if len(signal) < 100:
            raise HTTPException(
                status_code=400, 
                detail="Signal too short. Minimum 100 samples required."
            )
        
        # Extract features
        feature_set = feature_extractor.extract_from_signal(signal)
        X = feature_set.features.values
        
        # Aggregate windows (mean)
        X_agg = X.mean(axis=0, keepdims=True)
        
        # Predict
        pred = model.predict(X_agg)[0]
        proba = model.predict_proba(X_agg)[0]
        
        processing_time = (time.time() - start_time) * 1000
        
        # Build response
        class_probs = {
            cls: float(proba[i]) 
            for i, cls in enumerate(model.classes_)
        }
        
        return PredictionResponse(
            predicted_class=str(pred),
            confidence=float(np.max(proba)),
            class_probabilities=class_probs,
            features_used=X_agg.shape[1],
            processing_time_ms=processing_time,
        )
    
    @app.post("/predict/batch", response_model=BatchResponse)
    async def predict_batch(input_data: BatchInput):
        """
        Batch diagnosis for multiple signals.
        
        More efficient than multiple single calls.
        """
        if model is None or feature_extractor is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        import time
        start_time = time.time()
        
        predictions = []
        
        for i, signal_data in enumerate(input_data.signals):
            signal = np.array(signal_data)
            
            if len(signal) < 100:
                raise HTTPException(
                    status_code=400,
                    detail=f"Signal {i} too short. Minimum 100 samples required."
                )
            
            # Extract features
            feature_set = feature_extractor.extract_from_signal(signal)
            X = feature_set.features.values
            X_agg = X.mean(axis=0, keepdims=True)
            
            # Predict
            pred = model.predict(X_agg)[0]
            proba = model.predict_proba(X_agg)[0]
            
            class_probs = {
                cls: float(proba[j])
                for j, cls in enumerate(model.classes_)
            }
            
            predictions.append(PredictionResponse(
                predicted_class=str(pred),
                confidence=float(np.max(proba)),
                class_probabilities=class_probs,
                features_used=X_agg.shape[1],
                processing_time_ms=0,  # Set below
            ))
        
        total_time = (time.time() - start_time) * 1000
        
        # Update individual times
        for p in predictions:
            p.processing_time_ms = total_time / len(predictions)
        
        return BatchResponse(
            predictions=predictions,
            total_processing_time_ms=total_time,
        )
    
    return app


def run_server(model_path: str, feature_config: Dict, host: str = "0.0.0.0", port: int = 8000):
    """
    Run the API server.
    
    Args:
        model_path: Path to trained model
        feature_config: Feature extraction config
        host: Host to bind to
        port: Port number
    """
    try:
        import uvicorn
    except ImportError:
        raise ImportError("uvicorn not installed. Install with: pip install uvicorn")
    
    app = create_app(model_path, feature_config)
    uvicorn.run(app, host=host, port=port)
