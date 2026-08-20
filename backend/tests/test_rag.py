from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_rag_rejects_irrelevant_question():
    response = client.post(
        "/rag/answer",
        json={
            "query": "What color is the SmartHub?",
            "top_k": 3,
            "similarity_threshold": 0.25,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["retrieval_count"] == 0
    assert data["sources"] == []
    assert (
        data["answer"]
        == (
            "I could not find that information "
            "in the provided documents."
        )
    )


def test_rag_returns_relevant_source():
    response = client.post(
        "/rag/answer",
        json={
            "query": "What is the candidate's overall score?",
            "top_k": 3,
            "similarity_threshold": 0.25,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["retrieval_count"] >= 1
    assert len(data["sources"]) >= 1

    assert (
        data["sources"][0]["filename"]
        == "candidate_profile.txt"
    )

    assert data["answer"] == "7.5"