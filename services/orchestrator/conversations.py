from __future__ import annotations

import base64
import json
import sqlite3
import threading
import time
from pathlib import Path
from uuid import uuid4

from contracts.models import (
    MIR,
    AnalyzeResponse,
    ConversationDetail,
    ConversationMessage,
    ConversationSummary,
    TraceEvent,
)
from services.orchestrator.platform_context import (
    attachment_ids,
    capture_override,
    evidence,
    memories,
    owner,
    used_context,
)


class ConversationNotFoundError(LookupError):
    pass


class ConversationStore:
    """Small local SQLite store for capture context and bounded chat history."""

    def __init__(self, database_path: str = ":memory:") -> None:
        if database_path != ":memory:":
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(database_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._connection:
            self._connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    capture_id TEXT NOT NULL,
                    mir_json TEXT NOT NULL,
                    image_bytes BLOB NOT NULL,
                    mime_type TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    has_image INTEGER NOT NULL DEFAULT 0,
                    response_json TEXT,
                    created_at INTEGER NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_id, created_at);
                """
            )
            columns = {
                row[1] for row in self._connection.execute("PRAGMA table_info(conversations)")
            }
            if "owner_id" not in columns:
                self._connection.execute(
                    "ALTER TABLE conversations ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'legacy'"
                )
            if "expert_selection" not in columns:
                self._connection.execute(
                    """ALTER TABLE conversations ADD COLUMN expert_selection TEXT
                    NOT NULL DEFAULT '{"mode":"auto","expert_id":null}'"""
                )
            columns = {row[1] for row in self._connection.execute("PRAGMA table_info(messages)")}
            if "attachment_ids" not in columns:
                self._connection.execute(
                    "ALTER TABLE messages ADD COLUMN attachment_ids TEXT NOT NULL DEFAULT '[]'"
                )
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_conversation_owner "
                "ON conversations(owner_id, updated_at)"
            )

    def exists(self, conversation_id: str) -> bool:
        with self._lock:
            return (
                self._connection.execute(
                    "SELECT 1 FROM conversations WHERE id=? AND owner_id=?",
                    (conversation_id, owner.get()),
                ).fetchone()
                is not None
            )

    def set_expert(self, conversation_id: str, selection: dict[str, object]) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "UPDATE conversations SET expert_selection=? WHERE id=? AND owner_id=?",
                (json.dumps(selection), conversation_id, owner.get()),
            )

    @staticmethod
    def _now() -> int:
        return int(time.time() * 1000)

    def save_capture(
        self,
        conversation_id: str,
        capture_id: str,
        mir: MIR,
        image_bytes: bytes,
        mime_type: str,
    ) -> None:
        now = self._now()
        with self._lock, self._connection:
            existing = self._connection.execute(
                "SELECT owner_id FROM conversations WHERE id=?", (conversation_id,)
            ).fetchone()
            if existing and existing["owner_id"] != owner.get():
                raise ConversationNotFoundError("Conversation not found")
            self._connection.execute(
                """
                INSERT INTO conversations
                    (id, capture_id, mir_json, image_bytes, mime_type,
                     created_at, updated_at, owner_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    capture_id=excluded.capture_id,
                    mir_json=excluded.mir_json,
                    image_bytes=excluded.image_bytes,
                    mime_type=excluded.mime_type,
                    updated_at=excluded.updated_at
                """,
                (
                    conversation_id,
                    capture_id,
                    mir.model_dump_json(),
                    image_bytes,
                    mime_type,
                    now,
                    now,
                    owner.get(),
                ),
            )

    def capture_context(self, conversation_id: str) -> tuple[MIR, bytes, str, str]:
        with self._lock:
            row = self._connection.execute(
                "SELECT capture_id, mir_json, image_bytes, mime_type FROM conversations "
                "WHERE id=? AND owner_id=?",
                (conversation_id, owner.get()),
            ).fetchone()
        if row is None:
            raise ConversationNotFoundError(f"Conversation {conversation_id} was not found")
        override = capture_override.get()
        if override is not None and override[0] == conversation_id:
            return override[1]
        return (
            MIR.model_validate_json(row["mir_json"]),
            bytes(row["image_bytes"]),
            str(row["mime_type"]),
            str(row["capture_id"]),
        )

    def prompt_history(self, conversation_id: str, limit: int = 12) -> list[tuple[str, str]]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT role, content FROM messages
                WHERE conversation_id IN (SELECT id FROM conversations WHERE id=? AND owner_id=?)
                  AND role IN ('user', 'assistant')
                ORDER BY created_at DESC LIMIT ?
                """,
                (conversation_id, owner.get(), limit),
            ).fetchall()
        return [(str(row["role"]), str(row["content"])) for row in reversed(rows)]

    def previous_attachment_ids(self, conversation_id: str) -> list[str]:
        if not self.exists(conversation_id):
            return []
        with self._lock:
            rows = self._connection.execute(
                "SELECT attachment_ids FROM messages WHERE conversation_id=? "
                "ORDER BY created_at DESC",
                (conversation_id,),
            ).fetchall()
        return list(dict.fromkeys(item for row in rows for item in json.loads(row[0])))

    def append_exchange(
        self,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        response: AnalyzeResponse,
        *,
        user_has_image: bool,
        assistant_id: str,
    ) -> None:
        user_id = str(uuid4())
        now = self._now()
        if used_context.get() and evidence.get():
            response.sources = [
                {k: r[k] for k in ("file_id", "name", "ordinal")} for r in evidence.get()
            ]
            response.trace.append(
                TraceEvent(
                    stage="document_retrieval",
                    status="complete",
                    message=f"{len(response.sources)} document chunks supplied as evidence",
                )
            )
        if used_context.get() and memories.get():
            response.trace.append(
                TraceEvent(
                    stage="memory_retrieval",
                    status="complete",
                    message=f"{len(memories.get())} user-approved memories supplied",
                )
            )
        with self._lock, self._connection:
            if not self.exists(conversation_id):
                raise ConversationNotFoundError("Conversation not found")
            self._connection.execute(
                """INSERT INTO messages
                    (id, conversation_id, role, content, has_image, response_json,
                     created_at, attachment_ids)
                    VALUES (?, ?, 'user', ?, ?, NULL, ?, ?)""",
                (
                    user_id,
                    conversation_id,
                    user_content,
                    int(user_has_image),
                    now,
                    json.dumps(attachment_ids.get()),
                ),
            )
            self._connection.execute(
                """INSERT INTO messages
                    (id, conversation_id, role, content, has_image, response_json, created_at)
                    VALUES (?, ?, 'assistant', ?, 0, ?, ?)""",
                (
                    assistant_id,
                    conversation_id,
                    assistant_content,
                    response.model_dump_json(),
                    now + 1,
                ),
            )
            self._connection.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?", (now + 1, conversation_id)
            )

    def list_conversations(self) -> list[ConversationSummary]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT c.id, c.capture_id, c.mir_json, c.created_at, c.updated_at,
                    COALESCE((SELECT NULLIF(content, '') FROM messages
                              WHERE conversation_id=c.id AND role='user'
                              ORDER BY created_at LIMIT 1), '') AS first_user
                FROM conversations c WHERE c.owner_id=? ORDER BY c.updated_at DESC
                """,
                (owner.get(),),
            ).fetchall()
        summaries: list[ConversationSummary] = []
        for row in rows:
            mir = MIR.model_validate_json(row["mir_json"])
            first_user = str(row["first_user"] or "").strip()
            title = first_user[:72] if first_user else f"{mir.primary_modality.title()} capture"
            summaries.append(
                ConversationSummary(
                    id=row["id"],
                    title=title,
                    capture_id=row["capture_id"],
                    primary_modality=mir.primary_modality,
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
            )
        return summaries

    def get_conversation(self, conversation_id: str) -> ConversationDetail:
        with self._lock:
            conversation = self._connection.execute(
                "SELECT * FROM conversations WHERE id=? AND owner_id=?",
                (conversation_id, owner.get()),
            ).fetchone()
            if conversation is None:
                raise ConversationNotFoundError("Conversation not found")
            rows = self._connection.execute(
                "SELECT * FROM messages WHERE conversation_id=? ORDER BY created_at",
                (conversation_id,),
            ).fetchall()
        mir = MIR.model_validate_json(conversation["mir_json"])
        messages = [
            ConversationMessage(
                id=row["id"],
                role=row["role"],
                content=row["content"],
                timestamp=row["created_at"],
                has_image=bool(row["has_image"]),
                attachment_ids=json.loads(row["attachment_ids"]),
                response=(
                    AnalyzeResponse.model_validate_json(row["response_json"])
                    if row["response_json"]
                    else None
                ),
            )
            for row in rows
        ]
        first_user = next(
            (message.content for message in messages if message.role == "user" and message.content),
            "",
        )
        encoded = base64.b64encode(bytes(conversation["image_bytes"])).decode("ascii")
        return ConversationDetail(
            id=conversation["id"],
            title=first_user[:72] or f"{mir.primary_modality.title()} capture",
            capture_id=conversation["capture_id"],
            primary_modality=mir.primary_modality,
            created_at=conversation["created_at"],
            updated_at=conversation["updated_at"],
            messages=messages,
            image_data_url=f"data:{conversation['mime_type']};base64,{encoded}"
            if encoded
            else None,
            expert_selection=json.loads(conversation["expert_selection"]),
        )

    def close(self) -> None:
        with self._lock:
            self._connection.close()
