"""SQLite store: one row per run, one row per question in each run.

Per-question rows are kept in full (answer, retrieved passages, every metric, the judge's
reasons, latency, tokens, cost) so that a surprising number can be traced to the exact
question and passage without re-running anything.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(".rageval") / "runs.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    label           TEXT NOT NULL DEFAULT '',
    adapter         TEXT NOT NULL,
    git_sha         TEXT,
    config_json     TEXT NOT NULL,
    golden_hash     TEXT NOT NULL,
    golden_count    INTEGER NOT NULL,
    judge_json      TEXT,
    aggregates_json TEXT,
    by_type_json    TEXT,
    gate_json       TEXT,
    duration_s      REAL,
    status          TEXT NOT NULL DEFAULT 'running'
);
CREATE TABLE IF NOT EXISTS results (
    run_id         TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    item_id        TEXT NOT NULL,
    question       TEXT NOT NULL,
    qtype          TEXT NOT NULL,
    topic          TEXT NOT NULL DEFAULT '',
    status         TEXT NOT NULL,
    error          TEXT,
    answer         TEXT,
    abstained      INTEGER,
    passages_json  TEXT,
    metrics_json   TEXT,
    judge_json     TEXT,
    latency_ms     REAL,
    gen_model      TEXT,
    gen_usage_json TEXT,
    gen_cost_usd   REAL,
    judge_cost_usd REAL,
    extra_json     TEXT,
    PRIMARY KEY (run_id, item_id)
);
CREATE TABLE IF NOT EXISTS calibration (
    calibration_id TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    item_id        TEXT NOT NULL,
    metric         TEXT NOT NULL,
    status         TEXT NOT NULL,
    verdict        TEXT,
    reason         TEXT,
    judge_json     TEXT NOT NULL,
    cost_usd       REAL,
    PRIMARY KEY (calibration_id, item_id, metric)
);
"""

_JSON_COLUMNS = {
    "config_json": "config",
    "judge_json": "judge",
    "aggregates_json": "aggregates",
    "by_type_json": "by_type",
    "gate_json": "gate",
    "passages_json": "passages",
    "metrics_json": "metrics",
    "gen_usage_json": "gen_usage",
    "extra_json": "extra",
}


def default_db_path() -> Path:
    return Path(os.environ.get("RAGEVAL_DB") or DEFAULT_DB_PATH)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key in row.keys():
        value = row[key]
        if key in _JSON_COLUMNS:
            record[_JSON_COLUMNS[key]] = json.loads(value) if value else None
        else:
            record[key] = value
    return record


class Store:
    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    # --- runs -----------------------------------------------------------------------

    def create_run(
        self,
        *,
        label: str,
        adapter: str,
        config: dict[str, Any],
        golden_hash: str,
        golden_count: int,
        judge: dict[str, Any] | None,
        git_sha: str | None,
    ) -> str:
        run_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO runs (run_id, created_at, label, adapter, git_sha, config_json,"
                " golden_hash, golden_count, judge_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id, _now(), label, adapter, git_sha,
                    json.dumps(config, sort_keys=True), golden_hash, golden_count,
                    json.dumps(judge, sort_keys=True) if judge else None,
                ),
            )
        return run_id

    def add_result(self, run_id: str, row: dict[str, Any]) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO results (run_id, item_id, question, qtype, topic, status,"
                " error, answer, abstained, passages_json, metrics_json, judge_json, latency_ms,"
                " gen_model, gen_usage_json, gen_cost_usd, judge_cost_usd, extra_json)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id, row["item_id"], row["question"], row["qtype"], row.get("topic", ""),
                    row["status"], row.get("error"), row.get("answer"),
                    None if row.get("abstained") is None else int(row["abstained"]),
                    json.dumps(row.get("passages") or [], ensure_ascii=False),
                    json.dumps(row.get("metrics") or {}),
                    json.dumps(row["judge"], ensure_ascii=False) if row.get("judge") else None,
                    row.get("latency_ms"), row.get("gen_model"),
                    json.dumps(row.get("gen_usage") or {}),
                    row.get("gen_cost_usd"), row.get("judge_cost_usd"),
                    json.dumps(row.get("extra") or {}, ensure_ascii=False),
                ),
            )

    def finish_run(
        self,
        run_id: str,
        *,
        aggregates: dict[str, Any],
        by_type: dict[str, Any],
        duration_s: float,
        status: str = "complete",
    ) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "UPDATE runs SET aggregates_json = ?, by_type_json = ?, duration_s = ?, status = ?"
                " WHERE run_id = ?",
                (json.dumps(aggregates), json.dumps(by_type), duration_s, status, run_id),
            )

    def set_gate(self, run_id: str, gate: dict[str, Any]) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "UPDATE runs SET gate_json = ? WHERE run_id = ?", (json.dumps(gate), run_id)
            )

    def list_runs(self) -> list[dict[str, Any]]:
        """Every run, oldest first.

        Ordered by insertion (SQLite's rowid), not by ``created_at``: timestamps have
        one-second resolution, and two runs started in the same second (common in CI)
        would otherwise sort by the random suffix of their ids.
        """
        with closing(self._connect()) as connection:
            rows = connection.execute("SELECT * FROM runs ORDER BY rowid").fetchall()
        return [_decode(row) for row in rows]

    def get_run(self, reference: str = "latest") -> dict[str, Any]:
        """Find a run by id, by ``latest`` / ``latest~N``, or by label (its most recent run)."""
        runs = [run for run in self.list_runs() if run["status"] == "complete"]
        if not runs:
            raise LookupError(f"No completed runs in {self.path}. Start one with `rageval run`.")
        if reference == "latest" or reference.startswith("latest~"):
            back = int(reference.partition("~")[2] or 0)
            if back >= len(runs):
                raise LookupError(f"'{reference}' asks for more runs than the {len(runs)} stored.")
            return runs[-1 - back]
        for run in reversed(runs):
            if reference in (run["run_id"], run["label"]):
                return run
        raise LookupError(f"No run with id or label '{reference}' in {self.path}.")

    def results(self, run_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM results WHERE run_id = ? ORDER BY item_id", (run_id,)
            ).fetchall()
        return [_decode(row) for row in rows]

    def delete_run(self, run_id: str) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))

    # --- judge calibration --------------------------------------------------------------

    def add_calibration(
        self, calibration_id: str, item_id: str, verdict: dict[str, Any], judge: dict[str, Any],
        metric: str, cost_usd: float | None,
    ) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO calibration (calibration_id, created_at, item_id, metric,"
                " status, verdict, reason, judge_json, cost_usd) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    calibration_id, _now(), item_id, metric, verdict["status"],
                    verdict.get("verdict"), verdict.get("reason", ""),
                    json.dumps(judge, sort_keys=True), cost_usd,
                ),
            )

    def latest_calibration(self) -> list[dict[str, Any]]:
        """The judge's verdicts from the most recent calibration pass (empty if none ran)."""
        with closing(self._connect()) as connection:
            # Most recently written row, by insertion order (see ``list_runs``).
            latest = connection.execute(
                "SELECT calibration_id FROM calibration ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            if latest is None:
                return []
            rows = connection.execute(
                "SELECT * FROM calibration WHERE calibration_id = ? ORDER BY item_id, metric",
                (latest["calibration_id"],),
            ).fetchall()
        return [_decode(row) for row in rows]
