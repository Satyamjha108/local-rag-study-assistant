from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ingest_and_query_flow() -> None:
    ingest_resp = client.post(
        "/ingest",
        json={
            "doc_id": "cs301-trees",
            "content": "A B-Tree is a self-balancing search tree used in database indexing.",
            "source": "lecture-04",
        },
    )
    assert ingest_resp.status_code == 200
    assert ingest_resp.json()["chunks_added"] >= 1

    query_resp = client.post(
        "/query",
        json={"question": "What is a B-Tree used for?", "top_k": 2},
    )
    assert query_resp.status_code == 200
    body = query_resp.json()
    assert "B-Tree" in body["answer"]
    assert body["citations"][0]["doc_id"] == "cs301-trees"
