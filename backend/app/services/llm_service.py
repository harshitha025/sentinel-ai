import json
import re

import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:1b"

NOT_FOUND = (
    "I could not find that information "
    "in the provided documents."
)


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _extract_factual_tokens(text: str) -> list[str]:
    return re.findall(
        r"\$?\d+(?:[.,:/%-]\d+)*|[A-Za-z]+",
        text,
    )


def _answer_is_grounded(
    answer: str,
    context: str,
) -> bool:
    normalized_answer = _normalize(answer)
    normalized_context = _normalize(context)

    if not normalized_answer:
        return False

    # Strongest case:
    # the exact answer appears in retrieved evidence.
    if normalized_answer in normalized_context:
        return True

    answer_tokens = _extract_factual_tokens(answer)

    if not answer_tokens:
        return False

    # Every factual token returned by the model
    # must appear somewhere in the evidence.
    for token in answer_tokens:
        if _normalize(token) not in normalized_context:
            return False

    return True


def generate_grounded_answer(
    question: str,
    context: str,
) -> dict:
    prompt = f"""
You are SentinelAI.

Answer the user's question using ONLY the supplied document context.

STRICT RULES:

- Never use outside knowledge.
- Never guess.
- Never invent missing facts.
- Return the shortest possible factual answer.
- If the question asks for a score, return only that score.
- If the question asks for a date, return only that date.
- If the question asks for an amount, return only that amount.
- If the question asks for a number, return only that number or phrase.
- If the requested information is not explicitly present in the context,
  return exactly:
  {NOT_FOUND}

Examples:

Context:
Listening 8.5 Reading 6.0 Writing 6.0

Question:
What was the listening score?

Answer:
8.5

Context:
The SmartHub supports Wi-Fi 6 and Bluetooth 5.2.

Question:
What color is the SmartHub?

Answer:
{NOT_FOUND}

Context:
Employees receive 20 days of paid time off.

Question:
What is the employee's annual salary?

Answer:
{NOT_FOUND}

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
""".strip()

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.0,
            "num_predict": 40,
            "num_ctx": 2048,
        },
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=180,
        )

        response.raise_for_status()

    except requests.exceptions.Timeout as exc:
        raise RuntimeError(
            "The local Ollama model timed out."
        ) from exc

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"Could not communicate with Ollama: {exc}"
        ) from exc

    answer = (
        response.json()
        .get("response", "")
        .strip()
    )

    if "</think>" in answer:
        answer = (
            answer.split("</think>", 1)[1]
            .strip()
        )

    if not answer:
        return {
            "supported": False,
            "answer": NOT_FOUND,
        }

    if NOT_FOUND.lower() in answer.lower():
        return {
            "supported": False,
            "answer": NOT_FOUND,
        }

    if not _answer_is_grounded(
        answer=answer,
        context=context,
    ):
        return {
            "supported": False,
            "answer": NOT_FOUND,
        }

    return {
        "supported": True,
        "answer": answer,
    }