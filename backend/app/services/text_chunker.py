import re


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _split_long_text(
    text: str,
    chunk_size: int,
) -> list[str]:
    """
    Split long text at word boundaries instead of
    cutting through words.
    """
    words = text.split()

    chunks = []
    current_words = []
    current_length = 0

    for word in words:
        additional_length = (
            len(word)
            + (1 if current_words else 0)
        )

        if (
            current_words
            and current_length + additional_length
            > chunk_size
        ):
            chunks.append(
                " ".join(current_words)
            )

            current_words = [word]
            current_length = len(word)

        else:
            current_words.append(word)
            current_length += additional_length

    if current_words:
        chunks.append(
            " ".join(current_words)
        )

    return chunks


def chunk_text(
    text: str,
    chunk_size: int = 300,
    overlap_sentences: int = 1,
) -> list[str]:
    cleaned_text = " ".join(
        text.split()
    )

    if not cleaned_text:
        return []

    sentences = re.split(
        r"(?<=[.!?])\s+",
        cleaned_text,
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    chunks = []
    current_sentences = []
    current_length = 0

    for sentence in sentences:

        # OCR/PDF files sometimes contain huge
        # blocks with almost no punctuation.
        if len(sentence) > chunk_size:

            if current_sentences:
                chunks.append(
                    " ".join(
                        current_sentences
                    )
                )

                current_sentences = []
                current_length = 0

            long_chunks = _split_long_text(
                sentence,
                chunk_size,
            )

            chunks.extend(long_chunks)

            continue

        sentence_length = len(sentence)

        candidate_length = (
            current_length
            + sentence_length
            + (
                1
                if current_sentences
                else 0
            )
        )

        if candidate_length <= chunk_size:
            current_sentences.append(
                sentence
            )

            current_length = (
                candidate_length
            )

        else:
            if current_sentences:
                chunks.append(
                    " ".join(
                        current_sentences
                    )
                )

            # Sentence-level overlap instead of
            # slicing characters in the middle
            # of words.
            overlap = (
                current_sentences[
                    -overlap_sentences:
                ]
                if overlap_sentences > 0
                else []
            )

            current_sentences = (
                overlap
                + [sentence]
            )

            current_length = len(
                " ".join(
                    current_sentences
                )
            )

    if current_sentences:
        chunks.append(
            " ".join(
                current_sentences
            )
        )

    # Remove accidental duplicates.
    unique_chunks = []

    for chunk in chunks:
        chunk = chunk.strip()

        if (
            chunk
            and (
                not unique_chunks
                or chunk != unique_chunks[-1]
            )
        ):
            unique_chunks.append(
                chunk
            )

    return unique_chunks