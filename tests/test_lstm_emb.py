import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

api = "/api/lstm_emb/predict"
# ----------------------------
# 1. Example Input
# ----------------------------
example_input = {
    "context": "The Sun is the primary source of energy for the Earth.",
    "question": "Where do plants get the energy for photosynthesis?",
    "reasoning_steps": [
        "Plants use sunlight to create energy.",
        "The Sun provides light for photosynthesis.",
        "Electric bulbs help in photosynthesis."
    ]
}

# ----------------------------
# 2. Core Tests
# ----------------------------

def test_predict_endpoint_status():
    """Check that the /predict endpoint returns status 200."""
    response = client.post(api, json=example_input)
    assert response.status_code == 200


def test_predict_response_structure():
    """Check structure of returned JSON."""
    response = client.post(api, json=example_input)
    data = response.json()

    assert "context" in data
    assert "question" in data
    assert "results" in data
    assert isinstance(data["results"], list)
    assert len(data["results"]) == len(example_input["reasoning_steps"])


def test_each_result_has_required_fields():
    """Check that each reasoning step prediction contains required keys."""
    response = client.post(api, json=example_input)
    results = response.json()["results"]

    for item in results:
        assert "step" in item
        assert "prediction" in item
        assert "confidence" in item
        assert isinstance(item["prediction"], str)
        assert item["prediction"] in ["consistent", "inconsistent"]
        assert isinstance(item["confidence"], float)


def test_invalid_request_returns_error():
    """Ensure invalid input is handled properly."""
    bad_input = {"context": "Some text"}  # missing fields
    response = client.post(api, json=bad_input)
    assert response.status_code == 422  # validation error


def test_confidence_range():
    """Check confidence values are between 0 and 1."""
    response = client.post(api, json=example_input)
    results = response.json()["results"]
    for item in results:
        assert 0.0 <= item["confidence"] <= 1.0
