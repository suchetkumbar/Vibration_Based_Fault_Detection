"""REST API on a synthetic bundle (FastAPI TestClient)."""

import dataclasses
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from src.api import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client(synthetic_bundle):
    bundle, _ = synthetic_bundle
    with TestClient(create_app(bundle, drift_min_windows=20)) as c:
        yield c


@pytest.fixture(scope="module")
def sample(synthetic_samples):
    return synthetic_samples[0]


def recording_of(samples, s0):
    return [s for s in samples if s.condition == s0.condition and s.file_path.stem == s0.file_path.stem]


def test_health_and_info(client, synthetic_bundle):
    bundle, _ = synthetic_bundle
    h = client.get("/health").json()
    assert h["status"] == "healthy" and h["model_loaded"] and h["model_name"] == "rf_synthetic"
    info = client.get("/info").json()
    assert info["classes"] == bundle.classes
    assert info["axes"] == ["X", "Y", "Z"]
    assert info["n_features"] == len(bundle.feature_names)
    assert info["aggregation"] == "geomean"


def test_predict_matches_bundle(client, sample, synthetic_bundle):
    bundle, _ = synthetic_bundle
    r = client.post("/predict", json={"signal": sample.signal.tolist(), "axis": sample.axis})
    assert r.status_code == 200, r.text
    out = r.json()
    ref = bundle.predict_signal(sample.signal)
    assert out["predicted_class"] == ref["predicted_class"] == sample.condition
    assert out["probabilities"] == pytest.approx(ref["probabilities"])
    assert out["n_windows"] == ref["n_windows"]
    assert out["axis"] == sample.axis


def test_predict_axis_optional_and_case_insensitive(client, sample):
    assert client.post("/predict", json={"signal": sample.signal.tolist()}).status_code == 200
    r = client.post("/predict", json={"signal": sample.signal.tolist(), "axis": sample.axis.lower()})
    assert r.status_code == 200 and r.json()["axis"] == sample.axis


@pytest.mark.parametrize("signal, code, msg", [
    ([1.0, 2.0] * 50, 400, "too short"),        # 100 samples < min_length
    ([3.0] * 2000, 400, "constant"),
    ([1.0] * 100_001, 422, ""),                  # over MAX_SAMPLES
    ([], 422, ""),
])
def test_predict_rejects_bad_signals(client, signal, code, msg):
    r = client.post("/predict", json={"signal": signal})
    assert r.status_code == code, r.text
    assert msg in r.text


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_predict_rejects_non_finite(client, sample, bad):
    sig = [round(v, 3) for v in sample.signal.tolist()]
    body = json.dumps({"signal": sig}).replace(", ", f", {bad}, ", 1)
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert "NaN or infinite" in detail[0]["msg"]
    assert "input" not in detail[0]          # the signal is not echoed back


def test_predict_axis_validation(client, sample, synthetic_bundle):
    assert client.post("/predict", json={"signal": sample.signal.tolist(), "axis": "W"}).status_code == 422
    # a valid axis name the model was not trained on -> 400
    bundle, _ = synthetic_bundle
    with TestClient(create_app(dataclasses.replace(bundle, axes=["Z"]))) as c:
        r = c.post("/predict", json={"signal": sample.signal.tolist(), "axis": "X"})
        assert r.status_code == 400 and "axes" in r.text


def test_batch(client, synthetic_samples):
    some = synthetic_samples[::20][:4]
    items = [{"signal": s.signal.tolist(), "axis": s.axis} for s in some]
    r = client.post("/predict/batch", json={"signals": items})
    assert r.status_code == 200, r.text
    assert [p["predicted_class"] for p in r.json()["predictions"]] == [s.condition for s in some]

    items[2] = {"signal": [1.0] * 2000}
    r = client.post("/predict/batch", json={"signals": items})
    assert r.status_code == 400 and "signals[2]" in r.text
    assert client.post("/predict/batch", json={"signals": []}).status_code == 422
    too_many = [{"signal": [0.0, 1.0] * 200}] * 33
    assert client.post("/predict/batch", json={"signals": too_many}).status_code == 422


def test_recording_fuses_axes(client, synthetic_samples, synthetic_bundle):
    bundle, _ = synthetic_bundle
    rec = recording_of(synthetic_samples, synthetic_samples[0])
    body = {"signals": [{"signal": s.signal.tolist(), "axis": s.axis} for s in rec]}
    r = client.post("/predict/recording", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    ref = bundle.predict_recording([s.signal for s in rec], [s.axis for s in rec])
    assert out["probabilities"] == pytest.approx(ref["probabilities"])
    assert out["n_windows"] == ref["n_windows"]
    assert sorted(out["axes"]) == ["X", "Y", "Z"]
    dup = {"signals": [{"signal": rec[0].signal.tolist(), "axis": "X"}] * 2}
    assert client.post("/predict/recording", json=dup).status_code == 400


def test_drift_buffer(client, synthetic_samples):
    assert client.post("/drift/reset").status_code == 200
    assert client.get("/drift").json()["status"] == "insufficient_data"
    for s in synthetic_samples[::4]:
        client.post("/predict", json={"signal": s.signal.tolist()})
    d = client.get("/drift", params={"top": 3}).json()
    assert d["status"] in {"ok", "drift"}
    assert d["n_windows"] >= 20 and len(d["top_features"]) == 3
    calm = d["n_features_drifting"]
    # a large gain change must show up as more drift
    client.post("/drift/reset")
    for s in synthetic_samples[::4]:
        client.post("/predict", json={"signal": (20.0 * s.signal).tolist()})
    d = client.get("/drift").json()
    assert d["status"] == "drift" and d["n_features_drifting"] > calm


def test_missing_model_is_503(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as c:
        h = c.get("/health").json()
        assert h["status"] == "unhealthy" and not h["model_loaded"] and h["error"]
        assert c.post("/predict", json={"signal": [0.0, 1.0] * 500}).status_code == 503
        assert c.get("/info").status_code == 503


def test_main_requires_model(monkeypatch):
    from src.api import endpoints

    monkeypatch.delenv("FAULT_MODEL_PATH", raising=False)
    monkeypatch.setattr("sys.argv", ["endpoints"])
    with pytest.raises(SystemExit):
        endpoints.main()
