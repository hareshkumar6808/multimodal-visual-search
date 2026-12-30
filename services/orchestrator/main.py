import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from threading import RLock
from time import perf_counter
from typing import Annotated, cast

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import ValidationError

from contracts.models import (
    AnalyzePayload,
    AnalyzeResponse,
    ChatPayload,
    ConversationDetail,
    ConversationSummary,
    ProgressSnapshot,
    ProviderStatus,
)
from services.orchestrator.config import Settings, get_settings
from services.orchestrator.conversations import ConversationNotFoundError, ConversationStore
from services.orchestrator.images import InvalidImageError, validate_image
from services.orchestrator.perception import PerceptionUnavailableError, build_perception_adapter
from services.orchestrator.platform_api import (
    bearer,
    platform_router,
    prepare_chat,
    prepare_context,
    record_response,
)
from services.orchestrator.platform_context import local_only, owner, provider_attempt
from services.orchestrator.platform_store import PlatformStore
from services.orchestrator.providers.registry import (
    NoCompatibleProviderError,
    ProviderRegistry,
)
from services.orchestrator.routing import RuleRouter, UnifiedTaskRouter
from services.orchestrator.service import Orchestrator
from services.orchestrator.validation import ResponseValidationError

MAX_IMAGE_BYTES = 20 * 1024 * 1024


def build_orchestrator(settings: Settings) -> Orchestrator:
    perception = build_perception_adapter(
        settings.perception_mode, settings.app_env, settings.perception_module
    )
    return Orchestrator(
        perception,
        UnifiedTaskRouter(
            settings.ml_router_artifact_path,
            enabled=settings.ml_router_enabled,
            fallback=RuleRouter(settings.perception_confidence_threshold),
        ),
        ProviderRegistry.from_settings(settings),
        ConversationStore(settings.conversation_db_path),
    )


def create_app(orchestrator: Orchestrator | None = None, *, require_auth: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        yield
        active = cast(Orchestrator | None, application.state.orchestrator)
        if active is not None:
            await active.providers.aclose()
            active.conversations.close()

    app = FastAPI(title="Multimodal Visual Search Orchestrator", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"],
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "Accept", "Authorization"],
    )
    app.state.orchestrator = orchestrator
    init_lock = RLock()

    def get_orchestrator(settings: Annotated[Settings, Depends(get_settings)]) -> Orchestrator:
        with init_lock:
            if app.state.orchestrator is None:
                app.state.orchestrator = build_orchestrator(settings)
            return cast(Orchestrator, app.state.orchestrator)

    # Explicit opt-out is for compatibility tests only.
    auth_required = require_auth

    def get_platform() -> PlatformStore:
        with init_lock:
            active = get_orchestrator(get_settings())
            if not hasattr(app.state, "platform"):
                app.state.platform = PlatformStore(active.conversations)
            return cast(PlatformStore, app.state.platform)

    def budgets() -> dict[str, int]:
        return {
            provider.name: provider.daily_budget
            for provider in get_orchestrator(get_settings()).providers.providers
        }

    app.include_router(platform_router(get_platform, budgets))

    @app.middleware("http")
    async def authenticate(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        public = path in {"/api/auth/login", "/api/auth/register", "/api/health"}
        length = request.headers.get("content-length")
        if length and length.isdecimal() and int(length) > MAX_IMAGE_BYTES + 1024 * 1024:
            return JSONResponse({"detail": "Request exceeds upload size limit"}, status_code=413)
        if not path.startswith("/api/") or public or request.method == "OPTIONS":
            return await call_next(request)
        platform = get_platform()
        user = platform.authenticate(bearer(request))
        if user is None and auth_required:
            return JSONResponse({"detail": "Sign in to continue"}, status_code=401)
        owner_token = owner.set(user or "legacy")
        attempt_token = provider_attempt.set(platform.provider_attempt)
        privacy_token = local_only.set(bool(user) and not platform.settings()["cloud_allowed"])
        try:
            return await call_next(request)
        finally:
            owner.reset(owner_token)
            provider_attempt.reset(attempt_token)
            local_only.reset(privacy_token)

    @app.get("/api/health")
    async def health(
        service: Annotated[Orchestrator, Depends(get_orchestrator)],
    ) -> dict[str, object]:
        perception = service.perception.health()
        return {
            "status": "ok" if perception.get("available") else "degraded",
            "orchestrator": {"available": True, "version": "0.1.0"},
            "perception": perception,
            "providers": [
                {key: item[key] for key in ("name", "configured", "available", "capabilities")}
                for item in service.providers.safe_status()
            ],
        }

    @app.get("/api/providers", response_model=list[ProviderStatus])
    async def providers(
        service: Annotated[Orchestrator, Depends(get_orchestrator)],
    ) -> list[dict[str, object]]:
        statuses = service.providers.safe_status()
        if owner.get() == "legacy":
            return statuses
        totals = get_platform().analytics()
        per_provider = {p["provider"]: p for p in totals["providers"]}
        today = {p["provider"]: p["requests"] for p in totals["today_by_provider"]}
        for item in statuses:
            name = str(item["name"])
            scoped = per_provider.get(name, {})
            item.update(
                session_request_count=scoped.get("requests", 0),
                requests_today=today.get(name, 0),
                failures=scoped.get("failures", 0),
                average_latency_ms=scoped.get("average_latency_ms"),
            )
        return statuses

    @app.post("/api/analyze", response_model=AnalyzeResponse)
    async def analyze(
        image: Annotated[UploadFile, File()],
        payload_json: Annotated[str, Form()],
        service: Annotated[Orchestrator, Depends(get_orchestrator)],
    ) -> AnalyzeResponse:
        if not image.content_type or not image.content_type.startswith("image/"):
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "image must be an image file"
            )
        image_bytes = await image.read(MAX_IMAGE_BYTES + 1)
        if not image_bytes:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "image must not be empty")
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "image exceeds 20 MiB")
        try:
            detected_mime_type = validate_image(image_bytes)
        except InvalidImageError as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, f"malformed image: {exc}"
            ) from exc
        if image.content_type != detected_mime_type:
            raise HTTPException(415, "Declared image MIME does not match image content")
        try:
            payload = AnalyzePayload.model_validate(json.loads(payload_json))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT, f"invalid payload_json: {exc}"
            ) from exc
        platform = get_platform()
        prepare_context(platform, payload)
        if any(
            platform.file_row(identifier)["mime"].startswith("image/")
            for identifier in payload.attachment_ids
        ):
            raise HTTPException(
                422, "Send additional images through the conversation attachment path"
            )
        started = perf_counter()
        result = None
        try:
            result = await service.analyze(image_bytes, detected_mime_type, payload)
            if result.conversation_id:
                service.conversations.set_expert(
                    result.conversation_id, payload.expert_selection.model_dump()
                )
            return result
        except ConversationNotFoundError as exc:
            raise HTTPException(404, "Conversation not found") from exc
        except PerceptionUnavailableError as exc:
            service.progress.fail(payload.request_id, str(exc))
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
        except NoCompatibleProviderError as exc:
            service.progress.fail(payload.request_id, str(exc))
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
        except ResponseValidationError as exc:
            service.progress.fail(payload.request_id, str(exc))
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
        except Exception:
            service.progress.fail(payload.request_id, "Analysis stopped unexpectedly")
            raise
        finally:
            record_response(platform, started, result.model_dump() if result else None)

    @app.post("/api/chat", response_model=AnalyzeResponse)
    async def chat(
        payload: ChatPayload,
        service: Annotated[Orchestrator, Depends(get_orchestrator)],
    ) -> AnalyzeResponse:
        platform = get_platform()
        await prepare_chat(platform, service, payload, allow_new=auth_required)
        started = perf_counter()
        result = None
        try:
            result = await service.chat(payload)
            return result
        except ConversationNotFoundError as exc:
            service.progress.fail(payload.request_id, str(exc))
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
        except NoCompatibleProviderError as exc:
            service.progress.fail(payload.request_id, str(exc))
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
        except ResponseValidationError as exc:
            service.progress.fail(payload.request_id, str(exc))
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
        except Exception:
            service.progress.fail(payload.request_id, "Analysis stopped unexpectedly")
            raise
        finally:
            record_response(platform, started, result.model_dump() if result else None)

    def sse(iterator: AsyncIterator[dict[str, object]]) -> StreamingResponse:
        async def encoded() -> AsyncIterator[str]:
            started = perf_counter()
            result = None
            try:
                async for event in iterator:
                    event_type = str(event.get("type", "progress"))
                    if event_type == "done" and isinstance(event.get("response"), dict):
                        result = event["response"]
                    serialized = json.dumps(event, separators=(",", ":"))
                    yield f"event: {event_type}\ndata: {serialized}\n\n"
            finally:
                record_response(get_platform(), started, result)

        return StreamingResponse(
            encoded(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.post("/api/analyze/stream")
    async def analyze_stream(
        image: Annotated[UploadFile, File()],
        payload_json: Annotated[str, Form()],
        service: Annotated[Orchestrator, Depends(get_orchestrator)],
    ) -> StreamingResponse:
        image_bytes = await image.read(MAX_IMAGE_BYTES + 1)
        if not image.content_type or not image.content_type.startswith("image/"):
            raise HTTPException(
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "image must be an image file"
            )
        if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "invalid image size")
        try:
            mime_type = validate_image(image_bytes)
            if image.content_type != mime_type:
                raise HTTPException(415, "Declared image MIME does not match image content")
            payload = AnalyzePayload.model_validate(json.loads(payload_json))
        except (InvalidImageError, json.JSONDecodeError, ValidationError) as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        platform = get_platform()
        prepare_context(platform, payload)
        if any(
            platform.file_row(identifier)["mime"].startswith("image/")
            for identifier in payload.attachment_ids
        ):
            raise HTTPException(
                422, "Send additional images through the conversation attachment path"
            )
        return sse(service.stream_analyze(image_bytes, mime_type, payload))

    @app.post("/api/chat/stream")
    async def chat_stream(
        payload: ChatPayload,
        service: Annotated[Orchestrator, Depends(get_orchestrator)],
    ) -> StreamingResponse:
        await prepare_chat(get_platform(), service, payload, allow_new=auth_required)
        return sse(service.stream_chat(payload))

    @app.get("/api/progress/{request_id}", response_model=ProgressSnapshot)
    async def progress(
        request_id: str,
        service: Annotated[Orchestrator, Depends(get_orchestrator)],
    ) -> ProgressSnapshot:
        return service.progress.snapshot(request_id)

    @app.get("/api/conversations", response_model=list[ConversationSummary])
    async def conversations(
        service: Annotated[Orchestrator, Depends(get_orchestrator)],
    ) -> list[ConversationSummary]:
        return service.conversations.list_conversations()

    @app.get("/api/conversations/{conversation_id}", response_model=ConversationDetail)
    async def conversation(
        conversation_id: str,
        service: Annotated[Orchestrator, Depends(get_orchestrator)],
    ) -> ConversationDetail:
        try:
            return service.conversations.get_conversation(conversation_id)
        except ConversationNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc

    return app


app = create_app()
