# Inference image for the fault-diagnosis API.
#
# The model bundle is NOT baked in (models/artifacts/ is git-ignored and
# bundles are versioned separately). Mount it and point FAULT_MODEL_PATH at it:
#
#   docker build -t fault-diagnosis .
#   docker run --rm -p 8000:8000 \
#       -v "$(pwd)/models/artifacts:/models:ro" \
#       -e FAULT_MODEL_PATH=/models/random_forest_XYZ_fdb9996227.joblib \
#       fault-diagnosis
#
# The bundle is a joblib pickle: only mount bundles you produced yourself.
# Build the image with the same scikit-learn major/minor version that trained
# the bundle (recorded in bundle.metadata["versions"]).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, for layer caching
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install ".[api]" && useradd --create-home --uid 1000 app

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import json,urllib.request,sys; sys.exit(0 if json.load(urllib.request.urlopen('http://127.0.0.1:8000/health'))['model_loaded'] else 1)"

# create_app() reads FAULT_MODEL_PATH when called without arguments
CMD ["uvicorn", "src.api.endpoints:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
