from pathlib import Path
import time

import requests


BASE_URL = "http://127.0.0.1:8000"
DOCS_DIR = Path(__file__).parent / "sample_docs"


def upload_document(file_path: Path) -> dict:
    with file_path.open("rb") as file:
        files = {
            "file": (
                file_path.name,
                file,
                "text/plain",
            )
        }

        response = requests.post(
            f"{BASE_URL}/documents/upload",
            files=files,
            timeout=60,
        )

    response.raise_for_status()
    return response.json()


def process_document(document_id: str) -> dict:
    response = requests.post(
        f"{BASE_URL}/documents/{document_id}/process",
        timeout=300,
    )

    response.raise_for_status()
    return response.json()


def main():
    files = sorted(DOCS_DIR.glob("*.txt"))

    if not files:
        raise RuntimeError(
            f"No evaluation documents found in {DOCS_DIR}"
        )

    print(f"Found {len(files)} evaluation documents.")

    for index, file_path in enumerate(files, start=1):
        print(
            f"\n[{index}/{len(files)}] Uploading: "
            f"{file_path.name}"
        )

        uploaded = upload_document(file_path)

        document_id = uploaded["id"]

        print(f"Document ID: {document_id}")
        print("Processing document...")

        start = time.perf_counter()

        processed = process_document(document_id)

        elapsed = time.perf_counter() - start

        print(
            f"Status: {processed['status']}"
        )
        print(
            f"Characters extracted: "
            f"{processed['characters_extracted']}"
        )
        print(
            f"Chunks created: "
            f"{processed['chunks_created']}"
        )
        print(
            f"Processing time: "
            f"{elapsed:.2f}s"
        )

    print("\nEvaluation corpus ingestion complete.")


if __name__ == "__main__":
    main()