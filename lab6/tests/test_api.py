import json
from fastapi.testclient import TestClient
from src.api.app import app
from src.api.deps import get_service
from src.config import ROOT, CONFIG

client = TestClient(app)
house = json.loads((ROOT / "example.json").read_text())


def test_valid():
    response = client.post("/predict", json=house)
    assert response.status_code == 200
    assert response.json()["prediction"] > 0
    assert response.json()["currency"] == "USD"


def test_missing_field():
    data = house.copy()
    del data["YearBuilt"]
    assert client.post("/predict", json=data).status_code == 422


def test_negative_area():
    assert client.post("/predict", json=dict(house, GrLivArea=-2)).status_code == 422


def test_repeat():
    first = client.post("/predict", json=house)
    second = client.post("/predict", json=house)
    assert first.status_code == 200 and first.json() == second.json()


def test_unknown():
    data = dict(house, Neighborhood="NewDistrict")
    assert client.post("/predict", json=data).status_code == 200


def test_batch():
    response = client.post("/predict/batch", json=[house, house])
    assert response.json() == [client.post("/predict", json=house).json()] * 2


def test_batch_limits():
    for count in [0, 101]:
        assert client.post("/predict/batch", json=[house] * count).status_code == 422


def test_info():
    assert client.get("/health").json()["loaded"]
    assert client.get("/model/info").json()["version"] == CONFIG["version"]
    assert len(client.get("/features").json()["feature_order"]) == 12


def test_unavailable(monkeypatch):
    get_service.cache_clear()
    monkeypatch.setitem(CONFIG, "version", "missing_version")
    assert client.post("/predict", json=house).status_code == 503
