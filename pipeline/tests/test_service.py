from fastapi.testclient import TestClient

from pipeline.router import KNNRouter, RoutingTable
from pipeline.schema import ModelSpec
from pipeline.service import create_app
from pipeline.tests.test_router import make_aggregate


def make_app() -> TestClient:
    table = RoutingTable.from_dataframe(make_aggregate())
    router = KNNRouter(table, k=1, kappa=0.0, tau=0.7)
    models = [
        ModelSpec(model_id="m1", family="test", hosting="mock"),
        ModelSpec(model_id="m2", family="test", hosting="mock"),
    ]
    return TestClient(create_app(router, models))


def test_health():
    response = make_app().get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_route_endpoint():
    response = make_app().post(
        "/route",
        json={
            "prompt": "Write a function to add two integers",
            "task_type": "function_writing",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["selected_model"] == "m1"
    assert "reason" in payload


def test_openai_compatible_endpoint():
    response = make_app().post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Sort an integer list"}],
            "router": {"task_type": "algorithm"},
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["model"] == "m2"
    assert payload["router"]["selected_model"] == "m2"


def test_api_key_required_when_configured():
    table = RoutingTable.from_dataframe(make_aggregate())
    router = KNNRouter(table, k=1, kappa=0.0, tau=0.7)
    models = [ModelSpec(model_id="m1", family="test", hosting="mock")]
    client = TestClient(create_app(router, models, api_key="s3cret"))
    body = {"prompt": "Sort an integer list"}
    assert client.get("/health").status_code == 200
    assert client.post("/route", json=body).status_code == 401
    wrong = {"Authorization": "Bearer nope"}
    assert client.post("/route", json=body, headers=wrong).status_code == 401
    good = {"Authorization": "Bearer s3cret"}
    assert client.post("/route", json=body, headers=good).status_code == 200
