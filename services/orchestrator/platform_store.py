"""Local platform persistence. All data operations are scoped by authenticated owner."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import sqlite3
import time
from typing import Any
from uuid import uuid4

from services.orchestrator.attachments import inspect_attachment
from services.orchestrator.conversations import ConversationStore
from services.orchestrator.platform_context import owner
from services.perception.privacy import scan_privacy

SESSION_SECONDS = 12 * 3600
SECRET_PATTERN = re.compile(
    r"password|passcode|api[ _-]?key|secret|token|private[ _-]?key|credit card|ssn|"
    r"medical record|bank account|\b\d{12,19}\b|\bsk-[\w-]+",
    re.I,
)
WORDS = re.compile(r"\w{3,}", re.UNICODE)


class PlatformStore:
    def __init__(self, conversations: ConversationStore) -> None:
        self.conversations = conversations
        self.db = conversations._connection
        self.lock = conversations._lock
        with self.lock, self.db:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS platform_users (
                    id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL,
                    salt BLOB NOT NULL, password_hash BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS platform_sessions (
                    digest TEXT PRIMARY KEY, owner_id TEXT NOT NULL, expires INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS platform_settings (
                    owner_id TEXT PRIMARY KEY, cloud_allowed INTEGER NOT NULL DEFAULT 0,
                    attachments_allowed INTEGER NOT NULL DEFAULT 1,
                    memory_enabled INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS platform_files (
                    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, name TEXT NOT NULL,
                    mime TEXT NOT NULL, size INTEGER NOT NULL, original BLOB NOT NULL,
                    extracted TEXT NOT NULL, status TEXT NOT NULL, created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS platform_files_owner ON platform_files(owner_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS platform_chunks USING fts5(
                    owner_id UNINDEXED, file_id UNINDEXED, name UNINDEXED, ordinal UNINDEXED, text
                );
                CREATE TABLE IF NOT EXISTS platform_memories (
                    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, text TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS platform_usage (
                    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, day TEXT NOT NULL,
                    expert TEXT, provider TEXT, success INTEGER NOT NULL, latency_ms INTEGER,
                    api_calls INTEGER, provider_ms INTEGER, tokens INTEGER, cost REAL
                );
                CREATE INDEX IF NOT EXISTS platform_usage_owner ON platform_usage(owner_id, day);
                CREATE TABLE IF NOT EXISTS platform_provider_attempts (
                    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, day TEXT NOT NULL,
                    provider TEXT NOT NULL, success INTEGER NOT NULL,
                    latency_ms INTEGER, tokens INTEGER
                );
            """)
            columns = {
                row[1] for row in self.db.execute("PRAGMA table_info(platform_provider_attempts)")
            }
            if "tokens" not in columns:
                self.db.execute("ALTER TABLE platform_provider_attempts ADD COLUMN tokens INTEGER")

    @staticmethod
    def password_hash(password: str, salt: bytes) -> bytes:
        return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024**2)

    def register(self, username: str, password: str, claim_legacy: bool = False) -> str:
        username = username.strip().casefold()
        if not re.fullmatch(r"[a-z0-9_.-]{3,40}", username) or not 10 <= len(password) <= 128:
            raise ValueError("Use a 3–40 character username and 10–128 character password")
        user_id, salt = str(uuid4()), secrets.token_bytes(16)
        digest = self.password_hash(password, salt)
        with self.lock, self.db:
            first = self.db.execute("SELECT count(*) FROM platform_users").fetchone()[0] == 0
            if claim_legacy and not first:
                raise ValueError("Only the first local account may claim legacy history")
            try:
                self.db.execute(
                    "INSERT INTO platform_users VALUES (?, ?, ?, ?)",
                    (user_id, username, salt, digest),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("Username is already registered") from exc
            if claim_legacy:
                self.db.execute(
                    "UPDATE conversations SET owner_id=? WHERE owner_id='legacy'", (user_id,)
                )
        return self.session(user_id)

    def login(self, username: str, password: str) -> str:
        if len(password) > 128:
            raise ValueError("Invalid username or password")
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM platform_users WHERE username=?", (username.strip().casefold(),)
            ).fetchone()
        calculated = self.password_hash(password, bytes(row["salt"]) if row else bytes(16))
        if row is None or not hmac.compare_digest(calculated, bytes(row["password_hash"])):
            raise ValueError("Invalid username or password")
        return self.session(row["id"])

    @staticmethod
    def digest(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def session(self, user_id: str) -> str:
        token = secrets.token_urlsafe(32)
        with self.lock, self.db:
            self.db.execute("DELETE FROM platform_sessions WHERE expires<=?", (int(time.time()),))
            self.db.execute(
                "INSERT INTO platform_sessions VALUES (?, ?, ?)",
                (self.digest(token), user_id, int(time.time()) + SESSION_SECONDS),
            )
        return token

    def authenticate(self, token: str | None) -> str | None:
        if not token or len(token) > 128:
            return None
        with self.lock:
            row = self.db.execute(
                "SELECT owner_id FROM platform_sessions WHERE digest=? AND expires>?",
                (self.digest(token), int(time.time())),
            ).fetchone()
        return row["owner_id"] if row else None

    def logout(self, token: str) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM platform_sessions WHERE digest=?", (self.digest(token),))

    def settings(self) -> dict[str, bool]:
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM platform_settings WHERE owner_id=?", (owner.get(),)
            ).fetchone()
        return {
            key: bool(row[key]) if row else default
            for key, default in {
                "cloud_allowed": False,
                "attachments_allowed": True,
                "memory_enabled": False,
            }.items()
        }

    def save_settings(self, settings: dict[str, bool]) -> dict[str, bool]:
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO platform_settings VALUES (?, ?, ?, ?)",
                (
                    owner.get(),
                    settings["cloud_allowed"],
                    settings["attachments_allowed"],
                    settings["memory_enabled"],
                ),
            )
        return self.settings()

    @staticmethod
    def metadata(row: sqlite3.Row) -> dict[str, Any]:
        return {key: row[key] for key in ("id", "name", "mime", "size", "status", "created_at")}

    def upload(self, filename: str, mime: str, data: bytes) -> dict[str, Any]:
        name, canonical, text, status = inspect_attachment(filename, mime, data)
        file_id = str(uuid4())
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO platform_files VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    file_id,
                    owner.get(),
                    name,
                    canonical,
                    len(data),
                    data,
                    text,
                    status,
                    int(time.time()),
                ),
            )
            self._index(file_id, name, text)
        return self.file(file_id)

    def _index(self, file_id: str, name: str, text: str) -> None:
        self.db.execute(
            "DELETE FROM platform_chunks WHERE owner_id=? AND file_id=?", (owner.get(), file_id)
        )
        for ordinal, start in enumerate(range(0, len(text), 1000)):
            chunk = text[start : start + 1200].strip()
            if chunk:
                self.db.execute(
                    "INSERT INTO platform_chunks VALUES (?, ?, ?, ?, ?)",
                    (owner.get(), file_id, name, ordinal, chunk),
                )

    def file_row(self, file_id: str) -> sqlite3.Row:
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM platform_files WHERE id=? AND owner_id=?", (file_id, owner.get())
            ).fetchone()
        if not row:
            raise LookupError("Attachment not found")
        return row

    def file(self, file_id: str, preview: bool = False) -> dict[str, Any]:
        if not preview:
            with self.lock:
                row = self.db.execute(
                    "SELECT id,name,mime,size,status,created_at FROM platform_files "
                    "WHERE id=? AND owner_id=?",
                    (file_id, owner.get()),
                ).fetchone()
            if row is None:
                raise LookupError("Attachment not found")
            return self.metadata(row)
        row = self.file_row(file_id)
        result = self.metadata(row)
        if preview and row["mime"].startswith("image/"):
            result["preview_url"] = (
                f"data:{row['mime']};base64," + base64.b64encode(row["original"]).decode()
            )
        return result

    def files(self) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute(
                "SELECT id,name,mime,size,status,created_at FROM platform_files "
                "WHERE owner_id=? ORDER BY created_at DESC",
                (owner.get(),),
            ).fetchall()
        return [self.metadata(row) for row in rows]

    def delete_file(self, file_id: str) -> None:
        self.file_row(file_id)
        with self.lock, self.db:
            self.db.execute(
                "DELETE FROM platform_chunks WHERE owner_id=? AND file_id=?", (owner.get(), file_id)
            )
            self.db.execute(
                "DELETE FROM platform_files WHERE owner_id=? AND id=?", (owner.get(), file_id)
            )

    def reindex(self, file_id: str) -> None:
        row = self.file_row(file_id)
        with self.lock, self.db:
            self._index(file_id, row["name"], row["extracted"])

    def retrieve(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        stop = {
            "the",
            "and",
            "what",
            "which",
            "this",
            "that",
            "about",
            "from",
            "with",
            "please",
            "explain",
        }
        terms = list(
            dict.fromkeys(word.lower() for word in WORDS.findall(query) if word.lower() not in stop)
        )[:20]
        if not terms:
            return []
        match = " OR ".join('"' + word + '"' for word in terms)
        with self.lock:
            rows = self.db.execute(
                """SELECT file_id,name,ordinal,text FROM platform_chunks
                WHERE platform_chunks MATCH ? AND owner_id=?
                ORDER BY bm25(platform_chunks) LIMIT ?""",
                (match, owner.get(), limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def remember(self, text: str) -> str:
        text = text.strip()
        if not self.settings()["memory_enabled"]:
            raise ValueError("Enable memory first")
        if not text or len(text) > 1000 or SECRET_PATTERN.search(text) or scan_privacy(text):
            raise ValueError("Memory is empty, too long, or may contain sensitive data")
        memory_id = str(uuid4())
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO platform_memories VALUES (?, ?, ?)", (memory_id, owner.get(), text)
            )
        return memory_id

    def memories(self) -> list[dict[str, str]]:
        with self.lock:
            rows = self.db.execute(
                "SELECT id,text FROM platform_memories WHERE owner_id=?", (owner.get(),)
            ).fetchall()
        return [dict(row) for row in rows]

    def delete_memory(self, memory_id: str) -> None:
        with self.lock, self.db:
            self.db.execute(
                "DELETE FROM platform_memories WHERE owner_id=? AND id=?", (owner.get(), memory_id)
            )

    def recall(self, query: str) -> list[dict[str, str]]:
        if not self.settings()["memory_enabled"]:
            return []
        terms = set(WORDS.findall(query.lower()))
        return sorted(
            (m for m in self.memories() if terms & set(WORDS.findall(m["text"].lower()))),
            key=lambda m: -len(terms & set(WORDS.findall(m["text"].lower()))),
        )[:5]

    def usage(self, success: bool, latency: int, response: dict[str, Any] | None = None) -> None:
        route, metrics = (response or {}).get("route", {}), (response or {}).get("metrics", {})
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO platform_usage VALUES (?,?,date('now'),?,?,?,?,?,?,?,?)",
                (
                    str(uuid4()),
                    owner.get(),
                    route.get("expert"),
                    route.get("provider"),
                    success,
                    latency,
                    metrics.get("api_calls"),
                    metrics.get("provider_ms"),
                    metrics.get("tokens"),
                    metrics.get("cost"),
                ),
            )

    def provider_attempt(
        self, provider: str, success: bool, latency: int, tokens: int | None
    ) -> None:
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO platform_provider_attempts VALUES (?,?,date('now'),?,?,?,?)",
                (str(uuid4()), owner.get(), provider, success, latency, tokens),
            )

    def analytics(self) -> dict[str, Any]:
        with self.lock:
            total = self.db.execute(
                """SELECT count(*) requests,coalesce(sum(not success),0) failures,
                 avg(latency_ms) average_latency_ms,sum(tokens) tokens,sum(cost) cost
                 FROM platform_usage WHERE owner_id=?""",
                (owner.get(),),
            ).fetchone()
            attempts = self.db.execute(
                """SELECT count(*) api_calls, sum(tokens) tokens,
                count(tokens) token_reported_attempts FROM platform_provider_attempts
                WHERE owner_id=?""",
                (owner.get(),),
            ).fetchone()
            experts = self.db.execute(
                """SELECT expert,count(*) requests FROM platform_usage
                WHERE owner_id=? AND expert IS NOT NULL GROUP BY expert""",
                (owner.get(),),
            ).fetchall()
            providers = self.db.execute(
                """SELECT provider,count(*) requests,sum(not success) failures,
                avg(latency_ms) average_latency_ms,sum(tokens) tokens
                FROM platform_provider_attempts
                WHERE owner_id=? GROUP BY provider""",
                (owner.get(),),
            ).fetchall()
            days = self.db.execute(
                """SELECT day,count(*) requests,sum(not success) failures
                FROM platform_usage WHERE owner_id=? GROUP BY day ORDER BY day DESC""",
                (owner.get(),),
            ).fetchall()
            today = self.db.execute(
                """SELECT provider,count(*) requests FROM platform_provider_attempts
                WHERE owner_id=? AND day=date('now') GROUP BY provider""",
                (owner.get(),),
            ).fetchall()
        return {
            **dict(total),
            **dict(attempts),
            "experts": [dict(r) for r in experts],
            "providers": [dict(r) for r in providers],
            "days": [dict(r) for r in days],
            "today_by_provider": [dict(r) for r in today],
        }
