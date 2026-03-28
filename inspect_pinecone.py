#!/usr/bin/env python3
"""Inspect actual Pinecone vector IDs."""
import os
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv(Path(__file__).resolve().parent.parent / "adgm-corpus" / ".env")

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index("lexis-corpus")

stats = index.describe_index_stats()
print(f"Total vectors: {stats.total_vector_count}")
print(f"Namespaces: {dict(stats.namespaces)}")

# Query default namespace with dummy vector
dummy = [0.0] * 1024
results = index.query(vector=dummy, top_k=5, include_metadata=True, namespace="default")
print(f"\nQuery in 'default' namespace: {len(results.matches)} results")
for m in results.matches:
    print(f"  ID: {m.id}, score: {m.score:.4f}")
    for k, v in sorted(m.metadata.items()):
        if k == "text":
            print(f"    {k}: {str(v)[:60]}...")
        else:
            print(f"    {k}: {v}")

# Also try empty namespace
results2 = index.query(vector=dummy, top_k=5, include_metadata=True, namespace="")
print(f"\nQuery in '' namespace: {len(results2.matches)} results")
for m in results2.matches:
    print(f"  ID: {m.id}, score: {m.score:.4f}")
    for k, v in sorted(m.metadata.items()):
        if k == "text":
            print(f"    {k}: {str(v)[:60]}...")
        else:
            print(f"    {k}: {v}")

# List with namespace
print("\n=== List in 'default' namespace ===")
for page in index.list(namespace="default", limit=10):
    if isinstance(page, list):
        for vid in page[:10]:
            print(f"  {vid}")
    elif isinstance(page, str):
        print(f"  {page}")
    break
