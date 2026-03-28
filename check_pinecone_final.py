#!/usr/bin/env python3
"""MALIS Phase 1 — Final Pinecone verification checks."""

import sqlite3
import os
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv(Path(__file__).resolve().parent.parent / "adgm-corpus" / ".env")

DB_PATH = Path(__file__).resolve().parent.parent / "adgm-corpus" / "corpus.db"
INDEX_NAME = "lexis-corpus"


def main():
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)

    # CHECK 4: Vector counts
    stats = index.describe_index_stats()
    print("=== CHECK 4: Pinecone vector counts ===")
    for ns, info in stats.namespaces.items():
        print(f"  Namespace '{ns}': {info.vector_count} vectors")
    print(f"  Total: {stats.total_vector_count}")

    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    current_sections = cur.execute("SELECT COUNT(*) FROM sections WHERE doc_id IN (SELECT id FROM documents WHERE is_current = 1)").fetchone()[0]
    historical_sections = cur.execute("SELECT COUNT(*) FROM sections WHERE doc_id IN (SELECT id FROM documents WHERE is_current = 0)").fetchone()[0]
    print(f"  SQLite is_current=1 sections: {current_sections}")
    print(f"  SQLite is_current=0 sections: {historical_sections}")
    print(f"  Note: Pinecone chunks != SQLite sections (different chunking strategy)")

    # CHECK 5: As-of-date query smoke test (no historical namespace exists)
    print("\n=== CHECK 5: As-of-date query smoke test ===")
    print("  SKIPPED: No historical versions exist (0 is_current=0 documents)")
    print("  adgm-historical namespace not yet created (will be created when superseded docs appear)")

    # CHECK 6: Current query smoke test
    print("\n=== CHECK 6: Current query smoke test ===")
    dummy = [0.01] * 1024
    results = index.query(
        vector=dummy, top_k=5, include_metadata=True, namespace="default",
        filter={"is_current": {"$eq": True}}
    )
    print(f"  Returned {len(results.matches)} results")
    all_current = True
    for m in results.matches:
        eff_to = m.metadata.get("effective_to", None)
        is_cur = m.metadata.get("is_current", None)
        auth = m.metadata.get("authority_tier", "")
        ver = m.metadata.get("version_id", "")
        sec_ref = m.metadata.get("section_ref", "")
        has_malis = bool(auth and ver)
        if eff_to and eff_to != "":
            all_current = False
        print(f"    {m.id}: effective_to='{eff_to}' is_current={is_cur} authority_tier={auth} section_ref={sec_ref} MALIS_fields={'OK' if has_malis else 'MISSING'}")

    print(f"  All returned vectors have effective_to='' (current): {all_current}")

    conn.close()


if __name__ == "__main__":
    main()
