"""审计日志持久化：每次审计/改写审计落 SQLite，可追溯、可统计。

隐私口径：只存哈希与违规类型/明细，不存简历与改写稿原文，
避免把用户简历全文沉淀进日志库。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from pathlib import Path


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


class AuditLog:
    """SQLite 审计日志：append-only，支持列表与违规类型统计。"""

    def __init__(self, db_path: str | Path) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute(
            """CREATE TABLE IF NOT EXISTS audit_logs(
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              ts REAL, kind TEXT, passed INTEGER, degraded INTEGER,
              attempts INTEGER, violation_count INTEGER,
              violations_json TEXT, resume_sha TEXT, candidate_sha TEXT,
              trace_id TEXT, latency_ms REAL, retries INTEGER,
              triggered_rules TEXT)"""
        )
        # 旧库迁移：缺列则补
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(audit_logs)")}
        for col, typ in [
            ("trace_id", "TEXT"),
            ("latency_ms", "REAL"),
            ("retries", "INTEGER"),
            ("triggered_rules", "TEXT"),
        ]:
            if col not in cols:
                self.db.execute(f"ALTER TABLE audit_logs ADD COLUMN {col} {typ}")
        self.db.commit()

    def record(
        self,
        kind: str,
        resume_text: str,
        candidate_text: str,
        audit: dict,
        degraded: bool = False,
        attempts: int = 1,
        latency_ms: float | None = None,
        trace_id: str | None = None,
    ) -> dict:
        """落一条 Trace：trace_id/延迟/重试次数/触发规则全记录。"""
        violations = audit.get("violations", [])
        trace_id = trace_id or uuid.uuid4().hex[:16]
        triggered = sorted({v["type"] for v in violations})
        cur = self.db.execute(
            "INSERT INTO audit_logs(ts,kind,passed,degraded,attempts,"
            "violation_count,violations_json,resume_sha,candidate_sha,"
            "trace_id,latency_ms,retries,triggered_rules) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                time.time(),
                kind,
                int(bool(audit.get("passed"))),
                int(degraded),
                attempts,
                len(violations),
                json.dumps(violations, ensure_ascii=False),
                _sha(resume_text),
                _sha(candidate_text),
                trace_id,
                latency_ms,
                max(attempts - 1, 0),
                json.dumps(triggered, ensure_ascii=False),
            ),
        )
        self.db.commit()
        return {
            "id": cur.lastrowid,
            "trace_id": trace_id,
            "kind": kind,
            "passed": bool(audit.get("passed")),
            "violation_count": len(violations),
            "triggered_rules": triggered,
            "latency_ms": latency_ms,
            "retries": max(attempts - 1, 0),
        }

    def list(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (max(1, min(limit, 500)),)
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["violations"] = json.loads(d.pop("violations_json") or "[]")
            d["triggered_rules"] = json.loads(d.get("triggered_rules") or "[]")
            d["passed"] = bool(d["passed"])
            d["degraded"] = bool(d["degraded"])
            out.append(d)
        return out

    def stats(self) -> dict:
        total = self.db.execute(
            "SELECT COUNT(*) c, COALESCE(SUM(passed),0) p, "
            "COALESCE(SUM(degraded),0) d, "
            "COALESCE(SUM(violation_count),0) v FROM audit_logs"
        ).fetchone()
        by_type: dict[str, int] = {}
        for r in self.db.execute("SELECT violations_json FROM audit_logs"):
            for v in json.loads(r["violations_json"] or "[]"):
                by_type[v["type"]] = by_type.get(v["type"], 0) + 1
        return {
            "total": total["c"],
            "passed": total["p"],
            "degraded": total["d"],
            "violations": total["v"],
            "by_violation_type": by_type,
        }
