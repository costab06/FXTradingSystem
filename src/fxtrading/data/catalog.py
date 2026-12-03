"""Cooperative local-process catalog access.

Use the existing acquisition lock filename for compatibility with running agents.
Do not nest locked_catalog or catalog_lock in the same thread.
"""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import duckdb


@contextmanager
def catalog_lock(root):
    folder = Path(root).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".acquisition.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def locked_catalog(root, *, read_only=True):
    with catalog_lock(root):
        with duckdb.connect(str(Path(root).resolve() / "catalog.duckdb"),
                            read_only=read_only) as db:
            yield db
