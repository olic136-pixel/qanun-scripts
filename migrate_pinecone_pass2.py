#!/usr/bin/env python3
"""MALIS Phase 1 — Pinecone metadata migration pass 2.

Updates ALL vectors in Pinecone by doc_id lookup.
For each vector, reads its doc_id from existing metadata,
looks up the MALIS fields from SQLite documents table,
and patches the metadata.
"""

import sqlite3
import os
import sys
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv(Path(__file__).resolve().parent.parent / "adgm-corpus" / ".env")

DB_PATH = Path(__file__).resolve().parent.parent / "adgm-corpus" / "corpus.db"
INDEX_NAME = "lexis-corpus"
NAMESPACE = "default"
WORKERS = 20
FETCH_BATCH = 100


def get_doc_metadata(db_path):
    """Build doc_id -> MALIS metadata from documents table."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    rows = cur.execute("""
        SELECT id, effective_from, effective_to, authority_tier, version_id
        FROM documents
    """).fetchall()
    conn.close()

    doc_map = {}
    for doc_id, eff_from, eff_to, auth_tier, ver_id in rows:
        doc_map[doc_id] = {
            "effective_from": eff_from or "",
            "effective_to": eff_to or "",
            "authority_tier": auth_tier or "",
            "version_id": ver_id or "",
        }
    return doc_map


def update_vector(index, vid, metadata):
    try:
        index.update(id=vid, set_metadata=metadata, namespace=NAMESPACE)
        return (vid, True, None)
    except Exception as e:
        return (vid, False, str(e))


def main():
    print(f"Loading doc metadata from SQLite...")
    doc_map = get_doc_metadata(DB_PATH)
    print(f"Loaded metadata for {len(doc_map)} documents")

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pc.Index(INDEX_NAME)

    # List all vector IDs
    print("Listing all Pinecone vector IDs...")
    all_ids = []
    for page in index.list(namespace=NAMESPACE):
        if isinstance(page, list):
            all_ids.extend(page)
        elif isinstance(page, str):
            all_ids.append(page)
    print(f"Total vectors in Pinecone: {len(all_ids)}")

    # Extract doc_id from vector ID (format: doc_{doc_id}_chunk_{i})
    vid_to_docid = {}
    for vid in all_ids:
        parts = vid.split("_")
        # doc_123_chunk_0 -> doc_id = 123
        if len(parts) >= 4 and parts[0] == "doc" and parts[2] == "chunk":
            try:
                doc_id = int(parts[1])
                vid_to_docid[vid] = doc_id
            except ValueError:
                pass

    print(f"Parsed doc_id from {len(vid_to_docid)}/{len(all_ids)} vector IDs")

    # Check which already have the MALIS fields (from pass 1)
    # We'll update all anyway to ensure consistency
    to_update = {}
    no_doc_match = 0
    for vid, doc_id in vid_to_docid.items():
        if doc_id in doc_map:
            to_update[vid] = doc_map[doc_id]
        else:
            no_doc_match += 1

    print(f"Vectors to update: {len(to_update)} (no doc match: {no_doc_match})")

    if "--dry-run" in sys.argv:
        sample = list(to_update.items())[:5]
        for vid, meta in sample:
            print(f"  {vid} -> {meta}")
        return

    print(f"\n=== Updating {len(to_update)} vectors with {WORKERS} threads ===")

    updated = 0
    failed = 0
    start_time = time.time()
    total = len(to_update)
    done = 0

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(update_vector, index, vid, meta): vid
            for vid, meta in to_update.items()
        }

        for future in as_completed(futures):
            vid, success, error = future.result()
            done += 1
            if success:
                updated += 1
            else:
                failed += 1

            if done % 500 == 0 or done == total:
                elapsed = time.time() - start_time
                rate = done / elapsed if elapsed > 0 else 0
                pct = done / total * 100
                sys.stdout.write(
                    f"\r  Progress: {done}/{total} ({pct:.1f}%) | "
                    f"updated: {updated} | failed: {failed} | "
                    f"{rate:.0f} vec/s"
                )
                sys.stdout.flush()

    elapsed = time.time() - start_time
    print(f"\n\n=== COMPLETE ===")
    print(f"  vectors_updated: {updated}")
    print(f"  vectors_failed: {failed}")
    print(f"  time_elapsed: {elapsed:.1f}s")

    # Spot check
    print("\n=== Spot check: 5 random vectors ===")
    spot_ids = random.sample(list(to_update.keys()), min(5, len(to_update)))
    spot = index.fetch(ids=spot_ids, namespace=NAMESPACE)
    for vid, vec in spot.vectors.items():
        meta = dict(vec.metadata)
        print(f"  {vid}:")
        for key in ["effective_from", "effective_to", "authority_tier", "version_id"]:
            print(f"    {key}: {meta.get(key, '<MISSING>')}")


if __name__ == "__main__":
    main()
