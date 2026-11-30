import json

import pytest
from fastapi.testclient import TestClient

from medrag import MedicalRAG
from medrag.api import create_app
from medrag.cli import main


@pytest.fixture()
def client(rag: MedicalRAG) -> TestClient:
    return TestClient(create_app(rag))


def test_health_and_documents(client: TestClient):
    health = client.get("/health").json()
    assert health == {"status": "ok", "documents": 5, "chunks": health["chunks"],
                      "generator": "extractive"}
    documents = client.get("/documents").json()
    assert len(documents) == 5 and all(d["synthetic"] for d in documents)


def test_query_returns_cited_answer(client: TestClient):
    response = client.post("/query", json={"question": "First-line vasopressor in septic shock?"})
    assert response.status_code == 200
    body = response.json()
    assert not body["abstained"]
    assert body["citations"][0]["doc_type"] == "protocol"
    assert body["confidence"]["label"] in {"moderate", "low", "very_low"}
    assert body["disclaimer"]


def test_query_filters_and_validation(client: TestClient):
    body = client.post(
        "/query",
        json={"question": "antibiotics in septic shock", "doc_types": ["research_paper"]},
    ).json()
    assert {c["doc_type"] for c in body["citations"]} == {"research_paper"}

    assert client.post("/query", json={"question": "a"}).status_code == 422
    assert client.post("/query", json={"question": "sepsis", "top_k": 0}).status_code == 422
    assert client.post("/query", json={"question": "sepsis", "doc_types": ["blog"]}).status_code == 422


def test_ui_is_served(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert "Medical RAG Assistant" in response.text


def test_missing_index_reports_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDRAG_INDEX", str(tmp_path / "absent.json"))
    response = TestClient(create_app()).get("/health")
    assert response.status_code == 503
    assert "medrag ingest" in response.json()["detail"]


def test_cli_ingest_then_ask(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    index_path = tmp_path / "index.json"
    main(["--index", str(index_path), "ingest", "data/sample_corpus"])
    assert "Indexed 5 document(s)" in capsys.readouterr().out

    main(["--index", str(index_path), "ask", "First-line vasopressor in septic shock?", "--json"])
    answer = json.loads(capsys.readouterr().out)
    assert answer["citations"] and answer["generator"] == "extractive"

    main(["--index", str(index_path), "ask", "First-line vasopressor in septic shock?"])
    printed = capsys.readouterr().out
    assert "Confidence: MODERATE" in printed and "SYNTHETIC DEMO" in printed
