"""
REST API for fault diagnosis inference.

Provides endpoints for:
- Single signal prediction
- Batch prediction
- Model health check
"""

from .endpoints import create_app

__all__ = ["create_app"]
