import sqlite3
import uuid

NAMESPACE = uuid.UUID('6ba7b810-9dad-11d1-80b4-00c04fd430c8')
DB_PATH = '/Users/olivercook/ADGM/adgm-corpus/corpus.db'

conn = sqlite3.connect(DB_PATH)
conn.execute("PRAGMA journal_mode=WAL")
cur = conn.cursor()

rows = cur.execute("SELECT id, source_key, version_str FROM documents").fetchall()
print(f"Documents to process: {len(rows)}")

doc_version_map = {}
for doc_id, source_key, version_str in rows:
    name = source_key + (version_str or '')
    vid = str(uuid.uuid5(NAMESPACE, name))
    doc_version_map[doc_id] = vid

cur.executemany(
    "UPDATE documents SET version_id = ? WHERE id = ?",
    [(vid, doc_id) for doc_id, vid in doc_version_map.items()]
)
print(f"Documents updated: {cur.rowcount}")

cur.executemany(
    "UPDATE sections SET version_id = ? WHERE doc_id = ?",
    [(vid, doc_id) for doc_id, vid in doc_version_map.items()]
)
print(f"Sections updated: {cur.rowcount}")

conn.commit()

missing_docs = cur.execute("SELECT COUNT(*) FROM documents WHERE version_id IS NULL").fetchone()[0]
missing_secs = cur.execute("SELECT COUNT(*) FROM sections WHERE version_id IS NULL").fetchone()[0]
print(f"Documents missing version_id: {missing_docs}")
print(f"Sections missing version_id: {missing_secs}")

conn.close()
