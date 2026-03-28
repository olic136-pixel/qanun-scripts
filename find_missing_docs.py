#!/usr/bin/env python3
"""MALIS Phase 1 Step 6A — Find documents in SQLite with no vectors in Pinecone."""

import sqlite3
import os
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv(Path(__file__).resolve().parent.parent / "adgm-corpus" / ".env")

DB_PATH = Path(__file__).resolve().parent.parent / "adgm-corpus" / "corpus.db"
INDEX_NAME = "lexis-corpus"
NAMESPACE = "default"


def main():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)

    # List all vector IDs and extract doc_ids
    print("Listing Pinecone vectors...")
    pinecone_doc_ids = set()
    total_vectors = 0
    for page in index.list(namespace=NAMESPACE):
        ids = page if isinstance(page, list) else [page]
        for vid in ids:
            total_vectors += 1
            parts = vid.split("_")
            if len(parts) >= 4 and parts[0] == "doc" and parts[2] == "chunk":
                try:
                    pinecone_doc_ids.add(int(parts[1]))
                except ValueError:
                    pass
    print(f"Pinecone: {total_vectors} vectors from {len(pinecone_doc_ids)} documents")

    # Get all doc IDs from SQLite
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    sqlite_rows = cur.execute(
        "SELECT id, source_entity, doc_type, title FROM documents WHERE is_current = 1"
    ).fetchall()
    sqlite_doc_ids = {row[0] for row in sqlite_rows}
    print(f"SQLite: {len(sqlite_doc_ids)} is_current=1 documents")

    missing_doc_ids = sqlite_doc_ids - pinecone_doc_ids
    print(f"\nDocuments in SQLite but NOT in Pinecone: {len(missing_doc_ids)}")

    # Breakdown by entity/type
    missing_rows = [r for r in sqlite_rows if r[0] in missing_doc_ids]
    entity_type_counts = Counter((r[1], r[2]) for r in missing_rows)
    print("\nBreakdown of missing docs:")
    for (entity, dtype), count in entity_type_counts.most_common():
        print(f"  {entity} / {dtype}: {count}")

    # Count chunks these docs would produce (need full_text)
    missing_with_text = cur.execute(
        f"SELECT COUNT(*) FROM documents WHERE id IN ({','.join('?' for _ in missing_doc_ids)}) AND full_text IS NOT NULL AND length(full_text) > 0",
        list(missing_doc_ids)
    ).fetchone()[0]
    print(f"\nMissing docs with full_text: {missing_with_text}/{len(missing_doc_ids)}")

    # Save missing doc IDs
    print(f"\nMissing doc IDs (first 20): {sorted(missing_doc_ids)[:20]}")

    conn.close()


if __name__ == "__main__":
    main()
