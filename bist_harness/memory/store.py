"""SQLite memory: temporal (data versions), episodic (past analyses) and procedural (rules).

- Temporal memory: pointers to frozen data versions (content hashes) used by analyses; the
  data themselves live in the parquet caches.
- Episodic memory: complete decision records (state -> evidence -> action -> backtest ->
  human decision) for later replay and for retrieving similar past cases.
- Procedural memory: approved workflow order, tool permissions, validation rules and templates.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bist_harness.settings import DATA_DIR

DEFAULT_DB = DATA_DIR / "memory" / "harness.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS temporal_versions (
    kind TEXT NOT NULL, key TEXT NOT NULL, version TEXT NOT NULL, freeze_date TEXT,
    recorded_at TEXT NOT NULL, meta TEXT,
    PRIMARY KEY (kind, key, version)
);
CREATE TABLE IF NOT EXISTS decisions (
    analysis_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, ticker TEXT, sector TEXT,
    as_of TEXT, harness_version TEXT, agent_conclusion TEXT, gate_status TEXT,
    human_decision TEXT, record TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS procedural (
    key TEXT PRIMARY KEY, value TEXT NOT NULL, version INTEGER NOT NULL, updated_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    # ---------------------------------------------------------------- temporal
    def record_version(self, kind: str, key: str, version: str, freeze_date: str | None = None,
                       meta: dict | None = None) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO temporal_versions VALUES (?, ?, ?, ?, ?, ?)",
            (kind, key, version, freeze_date, _now(), json.dumps(meta or {}, default=str)),
        )
        self.conn.commit()

    def versions(self, kind: str | None = None, key: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM temporal_versions WHERE 1=1", []
        if kind:
            q, args = q + " AND kind = ?", [*args, kind]
        if key:
            q, args = q + " AND key = ?", [*args, key]
        return [dict(r) for r in self.conn.execute(q, args)]

    # ---------------------------------------------------------------- episodic
    def save_decision(self, record: dict[str, Any]) -> str:
        aid = record["analysis_id"]
        self.conn.execute(
            "INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (aid, record.get("created_at") or _now(), record.get("ticker"),
             record.get("sector"), record.get("as_of"), record.get("harness_version"),
             record.get("agent_conclusion"), record.get("gate_status"),
             record.get("human_decision"), json.dumps(record, default=str)),
        )
        self.conn.commit()
        return aid

    def update_decision(self, analysis_id: str, **fields) -> None:
        rec = self.get_decision(analysis_id)
        if rec is None:
            raise KeyError(analysis_id)
        rec.update(fields)
        self.conn.execute(
            "UPDATE decisions SET human_decision = ?, record = ? WHERE analysis_id = ?",
            (rec.get("human_decision"), json.dumps(rec, default=str), analysis_id),
        )
        self.conn.commit()

    def get_decision(self, analysis_id: str) -> dict | None:
        row = self.conn.execute("SELECT record FROM decisions WHERE analysis_id = ?",
                                (analysis_id,)).fetchone()
        return json.loads(row["record"]) if row else None

    def list_decisions(self, ticker: str | None = None, conclusion: str | None = None,
                       limit: int = 50) -> list[dict]:
        q, args = "SELECT * FROM decisions WHERE 1=1", []
        if ticker:
            q, args = q + " AND ticker = ?", [*args, ticker]
        if conclusion:
            q, args = q + " AND agent_conclusion = ?", [*args, conclusion]
        q += " ORDER BY created_at DESC LIMIT ?"
        return [dict(r) for r in self.conn.execute(q, [*args, limit])]

    def similar_cases(self, ticker: str, conclusion: str | None = None, limit: int = 5
                      ) -> list[dict]:
        """Past reviewed cases for the same ticker or the same conclusion."""
        rows = self.conn.execute(
            "SELECT record FROM decisions WHERE human_decision IS NOT NULL AND "
            "(ticker = ? OR agent_conclusion = ?) ORDER BY created_at DESC LIMIT ?",
            (ticker, conclusion, limit)).fetchall()
        return [json.loads(r["record"]) for r in rows]

    # ---------------------------------------------------------------- procedural
    def set_procedure(self, key: str, value: Any) -> int:
        row = self.conn.execute("SELECT version FROM procedural WHERE key = ?",
                                (key,)).fetchone()
        version = (row["version"] + 1) if row else 1
        self.conn.execute("INSERT OR REPLACE INTO procedural VALUES (?, ?, ?, ?)",
                          (key, json.dumps(value, default=str), version, _now()))
        self.conn.commit()
        return version

    def get_procedure(self, key: str) -> tuple[Any, int] | None:
        row = self.conn.execute("SELECT value, version FROM procedural WHERE key = ?",
                                (key,)).fetchone()
        return (json.loads(row["value"]), row["version"]) if row else None
