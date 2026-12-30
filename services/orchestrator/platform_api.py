"""Platform API router and per-turn preparation, independent of intelligent routing."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from io import BytesIO
from time import perf_counter
from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from contracts.models import MIR, AnalyzePayload, ChatPayload, ImageInfo, Modalities
from services.orchestrator.attachments import MAX_FILE_BYTES
from services.orchestrator.perception import PerceptionUnavailableError
from services.orchestrator.platform_context import (
    attachment_ids,
    capture_override,
    evidence,
    local_only,
    memories,
    owner,
    used_context,
)
from services.orchestrator.platform_store import SECRET_PATTERN, PlatformStore
from services.orchestrator.service import Orchestrator
from services.perception.privacy import scan_privacy

EXPERTS = [
    ("text/general", "Text Expert"),
    ("code/general", "Code Expert"),
    ("code/python", "Python Expert"),
    ("code/java", "Java Expert"),
    ("code/sql", "SQL Expert"),
    ("math/general", "Math Expert"),
    ("math/algebra", "Algebra Expert"),
    ("math/geometry", "Geometry Expert"),
    ("math/probability", "Probability Expert"),
    ("table/general", "Table Expert"),
    ("chart/general", "Chart Expert"),
    ("vision/general", "Vision Expert"),
    ("ui/general", "UI Expert"),
    ("text/biomedical", "Biomedical Expert"),
    ("text/legal", "Legal Expert"),
    ("text/finance", "Finance Expert"),
    ("general/general", "General Expert"),
]


class Credentials(BaseModel):
    username: str = Field(max_length=40)
    password: str = Field(max_length=128)
    claim_legacy: bool = False


class PrivacySettings(BaseModel):
    cloud_allowed: bool = False
    attachments_allowed: bool = True
    memory_enabled: bool = False


class MemoryInput(BaseModel):
    text: str = Field(max_length=1000)


def bearer(request: Request) -> str:
    value = request.headers.get("authorization", "")
    return value[7:] if value.lower().startswith("bearer ") else ""


def platform_router(
    get_store: Callable[[], PlatformStore], get_budgets: Callable[[], dict[str, int]]
) -> APIRouter:
    router = APIRouter()

    @router.post("/api/auth/register")
    def register(data: Credentials) -> dict[str, str]:
        try:
            return {"token": get_store().register(data.username, data.password, data.claim_legacy)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.post("/api/auth/login")
    def login(data: Credentials) -> dict[str, str]:
        try:
            return {"token": get_store().login(data.username, data.password)}
        except ValueError as exc:
            raise HTTPException(401, str(exc)) from exc

    @router.get("/api/auth/session")
    def session() -> dict[str, bool]:
        return {"authenticated": True}

    @router.post("/api/auth/logout")
    def logout(request: Request) -> dict[str, bool]:
        get_store().logout(bearer(request))
        return {"authenticated": False}

    @router.get("/api/capabilities")
    def capabilities() -> dict[str, Any]:
        # Stage 2 has no exclusive-route API. Do not claim manual routing is supported.
        return {
            "experts": [{"id": identifier, "label": label} for identifier, label in EXPERTS],
            "manual_experts_available": False,
        }

    @router.get("/api/platform/settings")
    def settings() -> dict[str, bool]:
        return get_store().settings()

    @router.put("/api/platform/settings")
    def update_settings(data: PrivacySettings) -> dict[str, bool]:
        return get_store().save_settings(data.model_dump())

    @router.post("/api/platform/files")
    async def upload(file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        store = get_store()
        if not store.settings()["attachments_allowed"]:
            raise HTTPException(403, "Attachment processing is disabled")
        data = await file.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(413, "Attachment exceeds 20 MiB")
        try:
            return store.upload(file.filename or "", file.content_type or "", data)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            await file.close()

    @router.get("/api/platform/files")
    def files() -> list[dict[str, Any]]:
        return get_store().files()

    @router.get("/api/platform/files/{file_id}")
    def file_info(file_id: str) -> dict[str, Any]:
        try:
            return get_store().file(file_id, preview=True)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc

    @router.delete("/api/platform/files/{file_id}")
    def delete_file(file_id: str) -> dict[str, bool]:
        try:
            get_store().delete_file(file_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"deleted": True}

    @router.post("/api/platform/files/{file_id}/reindex")
    def reindex(file_id: str) -> dict[str, bool]:
        try:
            get_store().reindex(file_id)
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"indexed": True}

    @router.get("/api/platform/memories")
    def memory_list() -> list[dict[str, str]]:
        return get_store().memories()

    @router.post("/api/platform/memories")
    def remember(data: MemoryInput) -> dict[str, str]:
        try:
            return {"id": get_store().remember(data.text)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.delete("/api/platform/memories/{memory_id}")
    def forget(memory_id: str) -> dict[str, bool]:
        get_store().delete_memory(memory_id)
        return {"deleted": True}

    @router.get("/api/platform/analytics")
    def analytics() -> dict[str, Any]:
        result = get_store().analytics()
        limits = get_budgets()
        counts = {item["provider"]: item["requests"] for item in result["today_by_provider"]}
        result["budgets"] = [
            {
                "provider": name,
                "your_attempts_today": counts.get(name, 0),
                "configured_daily_limit": limit if limit > 0 else None,
            }
            for name, limit in limits.items()
        ]
        result["budget_note"] = (
            "Limits apply to the configured provider; these are your "
            "recorded attempts today, not the shared account's balance."
        )
        return result

    return router


def image_bundle(images: list[tuple[str, bytes]]) -> bytes:
    """Use one labeled, bounded visual context, retaining the original files separately."""
    if len(images) == 1:
        with Image.open(BytesIO(images[0][1])) as image:
            output = BytesIO()
            tile = image.convert("RGB")
            tile.thumbnail((2048, 2048))
            tile.save(output, format="PNG")
            return output.getvalue()
    tiles = []
    for name, original in images:
        with Image.open(BytesIO(original)) as image:
            tile = image.convert("RGB")
            tile.thumbnail((1000, 750))
            tiles.append((name, tile))
    columns = 2
    row_height = 788
    canvas = Image.new("RGB", (2 * 1024, ((len(tiles) + 1) // 2) * row_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (name, tile) in enumerate(tiles):
        x, y = (index % columns) * 1024, (index // columns) * row_height
        draw.text((x + 10, y + 8), f"{index + 1}. {name[:70]}", fill="black")
        canvas.paste(tile, (x + 10, y + 30))
    output = BytesIO()
    canvas.save(output, format="PNG")
    return output.getvalue()


def prepare_context(store: PlatformStore, payload: AnalyzePayload | ChatPayload) -> list[Any]:
    if payload.expert_selection.mode == "manual":
        raise HTTPException(409, "Manual expert routing requires the Stage 3 routing integration")
    used_context.set(False)
    selected = list(dict.fromkeys(payload.attachment_ids))
    attachment_ids.set(tuple(selected))
    settings = store.settings()
    if selected and not settings["attachments_allowed"]:
        raise HTTPException(403, "Attachment processing is disabled")
    rows = []
    for identifier in selected:
        try:
            rows.append(store.file_row(identifier))
        except LookupError as exc:
            raise HTTPException(404, str(exc)) from exc
    if owner.get() != "legacy":
        local_only.set(not settings["cloud_allowed"])
    if (SECRET_PATTERN.search(payload.query or "") or scan_privacy(payload.query or "")) or any(
        (SECRET_PATTERN.search(row["extracted"]) or scan_privacy(row["extracted"])) for row in rows
    ):
        local_only.set(True)
    query = payload.query or ""
    document_chunks = []
    if settings["attachments_allowed"]:
        for row in rows:
            if row["extracted"]:
                document_chunks.append(
                    {
                        "file_id": row["id"],
                        "name": row["name"],
                        "ordinal": 0,
                        "text": row["extracted"][:1200],
                    }
                )
        if query:
            document_chunks += store.retrieve(query)
    unique = {(item["file_id"], item["ordinal"]): item for item in document_chunks}
    if any(
        (SECRET_PATTERN.search(item["text"]) or scan_privacy(item["text"]))
        for item in unique.values()
    ):
        local_only.set(True)
    if payload.conversation_id and any(
        (SECRET_PATTERN.search(text) or scan_privacy(text))
        for _, text in store.conversations.prompt_history(payload.conversation_id)
    ):
        local_only.set(True)
    evidence.set(tuple(unique.values()))
    memories.set(tuple(store.recall(query)))
    return rows


async def prepare_chat(
    store: PlatformStore, service: Orchestrator, payload: ChatPayload, allow_new: bool
) -> None:
    rows = prepare_context(store, payload)
    exists = service.conversations.exists(payload.conversation_id)
    if not exists:
        if not allow_new:
            raise HTTPException(404, "Conversation not found")
        # The legacy model requires ImageInfo; no pixels are synthesized or sent.
        mir = MIR(
            request_id=payload.request_id,
            image=ImageInfo(sha256=hashlib.sha256(b"").hexdigest(), width=1, height=1),
            context={"text_only": True},
            modalities=Modalities(text=1),
            primary_modality="text",
            overall_confidence=1,
        )
        try:
            service.conversations.save_capture(
                payload.conversation_id, payload.request_id, mir, b"", ""
            )
        except LookupError as exc:
            raise HTTPException(404, "Conversation not found") from exc
    previous = service.conversations.previous_attachment_ids(payload.conversation_id)
    known = {row["id"] for row in rows}
    if store.settings()["attachments_allowed"]:
        docs = sum(not row["mime"].startswith("image/") for row in rows)
        image_count = len(rows) - docs
        for identifier in previous:
            if identifier not in known:
                try:
                    meta = store.file(identifier)
                    if meta["mime"].startswith("image/"):
                        image_count += 1
                        if image_count > 6:
                            raise HTTPException(
                                422, "A conversation can process at most six uploaded images."
                            )
                        rows.append(store.file_row(identifier))
                    elif docs < 6:
                        docs += 1
                        rows.append(store.file_row(identifier))
                except LookupError:
                    continue  # explicitly deleted
    # Recent attached documents remain available for elliptical follow-ups such as "summarize it".
    # Explicit ranked matches take priority; bound extra context to the first chunks.
    known_chunks = {(item["file_id"], item["ordinal"]): item for item in evidence.get()}
    for row in rows[:6]:
        if row["extracted"]:
            known_chunks.setdefault(
                (row["id"], 0),
                {
                    "file_id": row["id"],
                    "name": row["name"],
                    "ordinal": 0,
                    "text": row["extracted"][:1200],
                },
            )
    evidence.set(tuple(known_chunks.values()))
    if any(
        (SECRET_PATTERN.search(item["text"]) or scan_privacy(item["text"]))
        for item in known_chunks.values()
    ):
        local_only.set(True)
    images = [(row["name"], row["original"]) for row in rows if row["mime"].startswith("image/")]
    if len(images) > 6:
        raise HTTPException(
            422,
            "This chat has more than six images. Start a new chat or delete images to continue.",
        )
    if images:
        prior_mir, original, _, capture_id = service.conversations.capture_context(
            payload.conversation_id
        )
        if original:
            images.insert(0, ("Previous screenshot", original))
        pixels = image_bundle(images)
        try:
            mir = await service.perception.analyze_capture(
                pixels, payload.context, payload.request_id
            )
        except PerceptionUnavailableError as exc:
            raise HTTPException(503, "Local image perception unavailable") from exc
        mir.context["combined_attachments"] = len(images) > 1
        # Every image is represented in the composite; local OCR and vision use that same context.
        capture_override.set((payload.conversation_id, (mir, pixels, "image/png", capture_id)))
        if prior_mir.privacy_flags or mir.privacy_flags:
            local_only.set(True)
    service.conversations.set_expert(payload.conversation_id, payload.expert_selection.model_dump())


def record_response(store: PlatformStore, started: float, response: dict[str, Any] | None) -> None:
    store.usage(response is not None, round((perf_counter() - started) * 1000), response)
