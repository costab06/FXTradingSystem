"""Immutable content-addressed Parquet partitions with a DuckDB manifest."""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import duckdb
import pandas as pd


class DataStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with duckdb.connect(str(self.root / "catalog.duckdb")) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS partitions (
                provider VARCHAR, dataset VARCHAR, partition_key VARCHAR,
                digest VARCHAR, path VARCHAR, row_count BIGINT,
                metadata JSON, retrieved_at TIMESTAMPTZ DEFAULT current_timestamp,
                PRIMARY KEY(provider, dataset, partition_key, digest))""")

    def put(self, provider, dataset, partition_key, frame, metadata):
        for name in (provider, dataset, partition_key):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("Invalid partition identifier")
        if frame.empty or not frame.columns.is_unique:
            raise ValueError("Empty partition or duplicate columns")
        meta = json.dumps(metadata, sort_keys=True, allow_nan=False)
        folder = self.root / "normalized" / provider / dataset / partition_key
        folder.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".parquet")
        os.close(fd)
        try:
            frame.to_parquet(tmp, index=False, compression="zstd" if dataset=="fx_minute" else "snappy")
            digest = hashlib.sha256(Path(tmp).read_bytes() + meta.encode()).hexdigest()
            target = folder / (digest + ".parquet")
            os.replace(tmp, target)
            with duckdb.connect(str(self.root / "catalog.duckdb")) as db:
                db.execute("""INSERT INTO partitions
                    (provider,dataset,partition_key,digest,path,row_count,metadata)
                    VALUES (?,?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
                    [provider,dataset,partition_key,digest,
                     str(target.relative_to(self.root)),len(frame),meta])
            return target
        finally:
            Path(tmp).unlink(missing_ok=True)

    def status(self):
        with duckdb.connect(str(self.root / "catalog.duckdb"), read_only=True) as db:
            return db.execute("SELECT * FROM partitions ORDER BY provider,dataset,partition_key,retrieved_at").df()
