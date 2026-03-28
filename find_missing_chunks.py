#!/usr/bin/env python3
"""MALIS Phase 1 Step 6A — Identify chunks in SQLite but not in Pinecone."""

import sqlite3
import os
import csv
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv(Path(__file__).resolve().parent.parent / "adgm-corpus" / ".env")

DB_PATH = Path(__file__).resolve().parent.parent / "adgm-corpus" / "corpus.db"
INDEX_NAME = "lexis-corpus"
NAMESPACE = "default"


def build_expected_ids(db_path):
    """Build the set of expected vector IDs from SQLite sections."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT s.doc_id
        FROM sections s
        JOIN documents d ON s.doc_id = d.id
        WHERE d.is_current = 1
        ORDER BY s.doc_id, s.id
    """).fetchall()
    conn.close()

    expected = []
    current_doc_id = None
    chunk_index = 0

    for (doc_id,) in rows:
        if doc_id != current_doc_id:
            current_doc_id = doc_id
            chunk_index = 0
        else:
            chunk_index += 1
        expected.append(f"doc_{doc_id}_chunk_{chunk_index}")

    return set(expected)


def get_pinecone_ids():
    """Get all vector IDs from Pinecone."""
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)

    existing = set()
    for page in index.list(namespace=NAMESPACE):
        if isinstance(page, list):
            existing.update(page)
        elif isinstance(page, str):
            existing.add(page)

    return existing


def main():
    print("Building expected IDs from SQLite...")
    expected = build_expected_ids(DB_PATH)
    print(f"Expected vectors (SQLite is_current=1 sections): {len(expected)}")

    print("Listing Pinecone vectors...")
    existing = get_pinecone_ids()
    print(f"Existing vectors (Pinecone): {len(existing)}")

    missing = expected - existing
    extra = existing - expected
    print(f"\nMissing from Pinecone (need embedding): {len(missing)}")
    print(f"In Pinecone but not in SQLite (orphaned): {len(extra)}")

    # Save missing to CSV
    out_path = Path(__file__).parent / "missing_chunks.csv"
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["vector_id"])
        for vid in sorted(missing):
            w.writerow([vid])
    print(f"\nMissing chunks saved to: {out_path}")

    # Also save orphaned for reference
    if extra:
        orphan_path = Path(__file__).parent / "orphaned_vectors.csv"
        with open(orphan_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["vector_id"])
            for vid in sorted(extra):
                w.writerow([vid])
        print(f"Orphaned vectors saved to: {orphan_path}")

    # Show some examples
    if missing:
        print(f"\nSample missing IDs: {sorted(missing)[:10]}")
    if extra:
        print(f"Sample orphaned IDs: {sorted(extra)[:10]}")


if __name__ == "__main__":
    main()
