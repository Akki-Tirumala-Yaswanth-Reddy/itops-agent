"""Conversation memory: a SQLite checkpointer that saves graph state per thread_id."""
import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from app.config import CHECKPOINTER_DB


def get_checkpointer(path: str | Path = CHECKPOINTER_DB) -> SqliteSaver:
    """Return a checkpointer that persists every graph step to a SQLite file.

    check_same_thread=False: FastAPI (Milestone 8) serves requests from several threads,
    and Python's sqlite3 refuses to share a connection across threads without it.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    return SqliteSaver(conn)