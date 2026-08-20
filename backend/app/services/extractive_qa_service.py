from functools import lru_cache
import re

import torch
from transformers import (
    AutoModelForQuestionAnswering,
    AutoTokenizer,
)


QA_MODEL = "deepset/roberta-base-squad2"

MAX_ANSWER_TOKENS = 12

# Positive means the extracted span must beat
# the model's "no answer" prediction by this margin.
NO_ANSWER_MARGIN = 0.0


@lru_cache
def get_qa_components():
    tokenizer = AutoTokenizer.from_pretrained(
        QA_MODEL,
        use_fast=True,
    )

    model = AutoModelForQuestionAnswering.from_pretrained(
        QA_MODEL
    )

    model.eval()

    return tokenizer, model


def _is_standalone_span(
    answer: str,
    context: str,
) -> bool:
    answer = answer.strip()

    if not answer:
        return False

    pattern = (
        r"(?<![A-Za-z0-9])"
        + re.escape(answer)
        + r"(?![A-Za-z0-9])"
    )

    return (
        re.search(
            pattern,
            context,
            flags=re.IGNORECASE,
        )
        is not None
    )


def extract_answer(
    question: str,
    context: str,
) -> dict:
    if not context.strip():
        return {
            "supported": False,
            "answer": "",
            "score": 0.0,
        }

    tokenizer, model = get_qa_components()

    encoded = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation="only_second",
        max_length=512,
        return_offsets_mapping=True,
    )

    offset_mapping = encoded.pop(
        "offset_mapping"
    )[0]

    sequence_ids = encoded.sequence_ids(0)

    with torch.no_grad():
        outputs = model(**encoded)

    start_logits = outputs.start_logits[0]
    end_logits = outputs.end_logits[0]

    context_indices = [
        index
        for index, sequence_id
        in enumerate(sequence_ids)
        if sequence_id == 1
    ]

    if not context_indices:
        return {
            "supported": False,
            "answer": "",
            "score": 0.0,
        }

    # SQuAD2 models use the first special token
    # as the null / no-answer position.
    null_score = float(
        (
            start_logits[0]
            + end_logits[0]
        ).item()
    )

    best_span_score = float("-inf")
    best_start = None
    best_end = None

    context_index_set = set(
        context_indices
    )

    # Look at the most likely start/end positions.
    top_start_indices = torch.topk(
        start_logits,
        k=min(20, len(start_logits)),
    ).indices.tolist()

    top_end_indices = torch.topk(
        end_logits,
        k=min(20, len(end_logits)),
    ).indices.tolist()

    for start_index in top_start_indices:
        if start_index not in context_index_set:
            continue

        for end_index in top_end_indices:
            if end_index not in context_index_set:
                continue

            if end_index < start_index:
                continue

            token_length = (
                end_index
                - start_index
                + 1
            )

            if token_length > MAX_ANSWER_TOKENS:
                continue

            span_score = float(
                (
                    start_logits[start_index]
                    + end_logits[end_index]
                ).item()
            )

            if span_score > best_span_score:
                best_span_score = span_score
                best_start = start_index
                best_end = end_index

    if (
        best_start is None
        or best_end is None
    ):
        return {
            "supported": False,
            "answer": "",
            "score": 0.0,
        }

    score_margin = (
        best_span_score
        - null_score
    )

    # Critical hallucination protection.
    #
    # If the model thinks "no answer" is at least
    # as likely as the best possible span, reject it.
    if score_margin <= NO_ANSWER_MARGIN:
        return {
            "supported": False,
            "answer": "",
            "score": score_margin,
        }

    start_char = int(
        offset_mapping[
            best_start
        ][0].item()
    )

    end_char = int(
        offset_mapping[
            best_end
        ][1].item()
    )

    if end_char <= start_char:
        return {
            "supported": False,
            "answer": "",
            "score": score_margin,
        }

    # Extract directly from original document text
    # so values like 8.5 remain exactly 8.5.
    answer = context[
        start_char:end_char
    ].strip()

    if not answer:
        return {
            "supported": False,
            "answer": "",
            "score": score_margin,
        }

    # Prevent partial-word extraction such as
    # "blue" from "Bluetooth".
    if not _is_standalone_span(
        answer=answer,
        context=context,
    ):
        return {
            "supported": False,
            "answer": "",
            "score": score_margin,
        }

    return {
        "supported": True,
        "answer": answer,
        "score": score_margin,
    }