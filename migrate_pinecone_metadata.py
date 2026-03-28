#!/usr/bin/env python3
"""MALIS Phase 1 — Pinecone metadata migration (concurrent).

Patches metadata on existing vectors without touching embeddings.
Adds: effective_from, effective_to, authority_tier, version_id

Uses ThreadPoolExecutor for ~50x speedup over sequential updates.
"""

import sqlite3
import os
import sys
import csv
import time
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv(Path(__file__).resolve().parent.parent / "adgm-corpus" / ".env")

DB_PATH = Path(__file__).resolve().parent.parent / "adgm-corpus" / "corpus.db"
INDEX_NAME = "lexis-corpus"
NAMESPACE = "default"
WORKERS = 20  # concurrent threads


def get_sections_metadata(db_path):
    """Build vector_id -> new metadata dict from SQLite."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    rows = cur.execute("""
        SELECT s.id, s.doc_id, s.effective_from, s.effective_to,
               s.authority_tier, s.version_id
        FROM sections s
        JOIN documents d ON s.doc_id = d.id
        WHERE d.is_current = 1
        ORDER BY s.doc_id, s.id
    """).fetchall()
    conn.close()

    metadata_map = {}
    current_doc_id = None
    chunk_index = 0

    for row in rows:
        sec_id, doc_id, eff_from, eff_to, auth_tier, ver_id = row
        if doc_id != current_doc_id:
            current_doc_id = doc_id
            chunk_index = 0
        else:
            chunk_index += 1

        vector_id = f"doc_{doc_id}_chunk_{chunk_index}"
        metadata_map[vector_id] = {
            "effective_from": eff_from or "",
            "effective_to": eff_to or "",
            "authority_tier": auth_tier or "",
            "version_id": ver_id or "",
        }

    return metadata_map


def update_vector(index, vid, metadata):
    """Update a single vector's metadata. Returns (vid, success, error)."""
    try:
        index.update(id=vid, set_metadata=metadata, namespace=NAMESPACE)
        return (vid, True, None)
    except Exception as e:
        err = str(e)
        if "not found" in err.lower() or "404" in err:
            return (vid, False, "not_found")
        return (vid, False, err)


def main():
    dry_run = "--dry-run" in sys.argv
    full_run = "--full" in sys.argv

    print(f"Loading SQLite metadata from {DB_PATH}...")
    metadata_map = get_sections_metadata(DB_PATH)
    print(f"Loaded metadata for {len(metadata_map)} vectors")

    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        print("ERROR: PINECONE_API_KEY not set")
        sys.exit(1)

    pc = Pinecone(api_key=api_key)
    index = pc.Index(INDEX_NAME)

    stats = index.describe_index_stats()
    print(f"Pinecone vectors: {stats.total_vector_count}")

    if dry_run or not full_run:
        print(f"\n=== DRY RUN: Updating 10 vectors ===")
        dry_ids = list(metadata_map.keys())[:10]

        before = index.fetch(ids=dry_ids, namespace=NAMESPACE)
        found = [vid for vid in dry_ids if vid in before.vectors]
        print(f"Found {len(found)}/{len(dry_ids)} vectors in Pinecone")

        for vid in found:
            index.update(id=vid, set_metadata=metadata_map[vid], namespace=NAMESPACE)

        after = index.fetch(ids=found, namespace=NAMESPACE)

        print("\nBefore/After comparison:")
        for vid in found:
            b_meta = dict(before.vectors[vid].metadata)
            a_meta = dict(after.vectors[vid].metadata)
            print(f"\n  {vid}:")
            for key in ["effective_from", "effective_to", "authority_tier", "version_id"]:
                b_val = b_meta.get(key, "<missing>")
                a_val = a_meta.get(key, "<missing>")
                print(f"    {key}: {b_val} -> {a_val}")

        if not full_run:
            print("\nDry run complete. Run with --full to update all vectors.")
            return

    if full_run:
        # First, get all vector IDs that actually exist in Pinecone
        print(f"\nListing existing Pinecone vector IDs...")
        existing_ids = set()
        for page in index.list(namespace=NAMESPACE):
            if isinstance(page, list):
                existing_ids.update(page)
            elif isinstance(page, str):
                existing_ids.add(page)
        print(f"Found {len(existing_ids)} vectors in Pinecone")

        # Filter to only update vectors that exist
        to_update = {vid: meta for vid, meta in metadata_map.items() if vid in existing_ids}
        not_in_pinecone = len(metadata_map) - len(to_update)
        print(f"Vectors to update: {len(to_update)} (skipping {not_in_pinecone} not in Pinecone)")

        print(f"\n=== FULL RUN: Updating {len(to_update)} vectors with {WORKERS} threads ===")

        failures = []
        updated = 0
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
                    failures.append({
                        "vector_id": vid,
                        "error": error,
                        "timestamp": datetime.utcnow().isoformat()
                    })

                if done % 500 == 0 or done == total:
                    elapsed = time.time() - start_time
                    rate = done / elapsed if elapsed > 0 else 0
                    pct = done / total * 100
                    sys.stdout.write(
                        f"\r  Progress: {done}/{total} ({pct:.1f}%) | "
                        f"updated: {updated} | failed: {len(failures)} | "
                        f"{rate:.0f} vec/s"
                    )
                    sys.stdout.flush()

        elapsed = time.time() - start_time
        print(f"\n\n=== COMPLETE ===")
        print(f"  vectors_updated: {updated}")
        print(f"  vectors_not_in_pinecone: {not_in_pinecone}")
        print(f"  vectors_failed: {len(failures)}")
        print(f"  time_elapsed: {elapsed:.1f}s")

        if failures:
            fail_path = Path(__file__).parent / "migration_failures.csv"
            with open(fail_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["vector_id", "error", "timestamp"])
                w.writeheader()
                w.writerows(failures)
            print(f"  Failures logged to: {fail_path}")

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
