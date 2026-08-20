import json
import time
from pathlib import Path
from statistics import median

import requests


API_URL = "http://127.0.0.1:8000/rag/answer"
DATASET_PATH = Path(__file__).parent / "rag_eval_dataset.json"
RESULTS_PATH = Path(__file__).parent / "rag_eval_results.json"


def load_dataset():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def percentile(values, percentile_value):
    values = sorted(values)

    if not values:
        return 0.0

    index = (len(values) - 1) * percentile_value
    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    fraction = index - lower

    return (
        values[lower] * (1 - fraction)
        + values[upper] * fraction
    )


def evaluate_case(case):
    payload = {
        "query": case["question"],
        "top_k": 3,
        "similarity_threshold": 0.25,
    }

    start = time.perf_counter()

    response = requests.post(
        API_URL,
        json=payload,
        timeout=300,
    )

    latency = time.perf_counter() - start

    response.raise_for_status()
    data = response.json()

    sources = data.get("sources", [])
    answer = data.get("answer", "")
    retrieved = data.get("retrieval_count", 0) > 0

    retrieval_correct = (
        retrieved == case["should_retrieve"]
    )

    expected_answer = case["expected_answer"]

    if expected_answer is None:
        answer_correct = not retrieved
    else:
        answer_correct = (
            expected_answer.lower()
            in answer.lower()
        )

    expected_filename = case["expected_filename"]

    if expected_filename is None:
        citation_correct = len(sources) == 0
    else:
        citation_correct = any(
            source.get("filename") == expected_filename
            for source in sources
        )

    return {
        "question": case["question"],
        "answer": answer,
        "expected_answer": expected_answer,
        "expected_filename": expected_filename,
        "retrieved": retrieved,
        "retrieval_correct": retrieval_correct,
        "answer_correct": answer_correct,
        "citation_correct": citation_correct,
        "retrieval_count": data.get("retrieval_count", 0),
        "sources": sources,
        "latency_seconds": round(latency, 3),
    }


def main():
    dataset = load_dataset()
    results = []

    for index, case in enumerate(dataset, start=1):
        print(
            f"\n[{index}/{len(dataset)}] "
            f"{case['question']}"
        )

        try:
            result = evaluate_case(case)
            results.append(result)

            print(f"Answer: {result['answer']}")
            print(
                f"Retrieval correct: "
                f"{result['retrieval_correct']}"
            )
            print(
                f"Answer correct: "
                f"{result['answer_correct']}"
            )
            print(
                f"Citation correct: "
                f"{result['citation_correct']}"
            )
            print(
                f"Latency: "
                f"{result['latency_seconds']:.3f}s"
            )

        except Exception as exc:
            print(f"FAILED: {exc}")

            results.append(
                {
                    "question": case["question"],
                    "error": str(exc),
                    "retrieval_correct": False,
                    "answer_correct": False,
                    "citation_correct": False,
                    "latency_seconds": 0.0,
                }
            )

    total = len(results)

    retrieval_accuracy = (
        sum(
            r["retrieval_correct"]
            for r in results
        )
        / total
    )

    answer_accuracy = (
        sum(
            r["answer_correct"]
            for r in results
        )
        / total
    )

    citation_accuracy = (
        sum(
            r["citation_correct"]
            for r in results
        )
        / total
    )

    latencies = [
        r["latency_seconds"]
        for r in results
        if r["latency_seconds"] > 0
    ]

    average_latency = (
        sum(latencies) / len(latencies)
        if latencies
        else 0
    )

    p50_latency = median(latencies) if latencies else 0
    p95_latency = percentile(latencies, 0.95)

    answerable = [
        r
        for r, case in zip(results, dataset)
        if case["should_retrieve"]
    ]

    unanswerable = [
        r
        for r, case in zip(results, dataset)
        if not case["should_retrieve"]
    ]

    retrieval_hit_rate = (
        sum(r["citation_correct"] for r in answerable)
        / len(answerable)
        if answerable
        else 0
    )

    rejection_accuracy = (
        sum(
            not r.get("retrieved", False)
            for r in unanswerable
        )
        / len(unanswerable)
        if unanswerable
        else 0
    )

    print("\n================================")
    print("SentinelAI RAG Evaluation")
    print("================================")
    print(f"Cases: {total}")
    print(
        f"Retrieval accuracy: "
        f"{retrieval_accuracy:.2%}"
    )
    print(
        f"Retrieval hit rate: "
        f"{retrieval_hit_rate:.2%}"
    )
    print(
        f"Rejection accuracy: "
        f"{rejection_accuracy:.2%}"
    )
    print(
        f"Answer accuracy: "
        f"{answer_accuracy:.2%}"
    )
    print(
        f"Citation accuracy: "
        f"{citation_accuracy:.2%}"
    )
    print(
        f"Average latency: "
        f"{average_latency:.2f}s"
    )
    print(
        f"P50 latency: "
        f"{p50_latency:.2f}s"
    )
    print(
        f"P95 latency: "
        f"{p95_latency:.2f}s"
    )

    with RESULTS_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            results,
            file,
            indent=2,
        )

    print(
        f"\nDetailed results saved to: "
        f"{RESULTS_PATH}"
    )


if __name__ == "__main__":
    main()