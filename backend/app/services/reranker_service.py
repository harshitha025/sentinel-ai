from functools import lru_cache

import torch
from sentence_transformers import CrossEncoder


RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


@lru_cache
def get_reranker() -> CrossEncoder:
    return CrossEncoder(
        RERANKER_MODEL,
        activation_fn=torch.nn.Sigmoid(),
    )


def rerank_chunks(
    query: str,
    rows,
) -> list[dict]:
    if not rows:
        return []

    model = get_reranker()

    pairs = [
        (query, row.content)
        for row in rows
    ]

    scores = model.predict(pairs)

    results = []

    for row, score in zip(rows, scores):
        results.append(
            {
                "row": row,
                "rerank_score": float(score),
            }
        )

    return sorted(
        results,
        key=lambda item: item["rerank_score"],
        reverse=True,
    )