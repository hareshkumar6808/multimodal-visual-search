"""Stage 3 platform tests with deterministic providers and no external calls."""

import json
from io import BytesIO

import pytest
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter

from contracts.models import MIR, ImageInfo, Modalities, OCRResult
from services.orchestrator.attachments import inspect_attachment
from services.orchestrator.conversations import ConversationStore
from services.orchestrator.main import create_app
from services.orchestrator.perception import MockPerceptionAdapter
from services.orchestrator.platform_context import owner
from services.orchestrator.platform_store import PlatformStore
from services.orchestrator.providers.mock import MockProvider
from services.orchestrator.providers.registry import ProviderRegistry
from services.orchestrator.routing import RuleRouter
from services.orchestrator.service import Orchestrator


def make_app(path=":memory:"):
    local = MockProvider(name="local", response="Answer using the supplied evidence")
    cloud = MockProvider(name="gemini", response="Cloud answer")
    mir = MIR(
        request_id="mock",
        image=ImageInfo(sha256="a" * 64, width=32, height=32),
        modalities=Modalities(image=1),
        primary_modality="image",
        visual_required=True,
        overall_confidence=1,
        ocr=OCRResult(text="A test image"),
        objects=[
            {"id": "r1", "bbox": {"x": 0, "y": 0, "width": 12, "height": 12}, "type": "image"}
        ],
    )
    service = Orchestrator(
        MockPerceptionAdapter(mir),
        RuleRouter(),
        ProviderRegistry([local, cloud]),
        ConversationStore(str(path)),
    )
    return create_app(service), local, cloud


def register(client, username, claim=False):
    response = client.post(
        "/api/auth/register",
        json={"username": username, "password": "safe-test-passphrase", "claim_legacy": claim},
    )
    assert response.status_code == 200, response.text
    return {"Authorization": "Bearer " + response.json()["token"]}


def upload(client, headers, name, data, mime):
    result = client.post("/api/platform/files", headers=headers, files={"file": (name, data, mime)})
    assert result.status_code == 200, result.text
    return result.json()


def payload(conversation="chat-1", request="request-1", query="What is the project?", ids=()):
    return {
        "conversation_id": conversation,
        "request_id": request,
        "query": query,
        "attachment_ids": list(ids),
        "expert_selection": {"mode": "auto", "expert_id": None},
    }


def done(response):
    assert response.status_code == 200, response.text
    events = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]
    return next(e["response"] for e in events if e["type"] == "done")


def png():
    out = BytesIO()
    Image.new("RGB", (32, 32), "blue").save(out, "PNG")
    return out.getvalue()


def test_attachment_validation_and_extraction():
    assert (
        inspect_attachment("../hello.csv", "text/csv", b"fruit,amount\nApple,4")[0] == "hello.csv"
    )
    assert inspect_attachment("photo.png", "image/png", png())[3] == "image_ready"
    for extension, format_, mime in [
        ("jpg", "JPEG", "image/jpeg"),
        ("webp", "WEBP", "image/webp"),
        ("gif", "GIF", "image/gif"),
    ]:
        out = BytesIO()
        Image.new("RGB", (4, 4), "red").save(out, format_)
        assert inspect_attachment("photo." + extension, mime, out.getvalue())[1] == mime
    document = Document()
    document.add_paragraph("Project handbook")
    out = BytesIO()
    document.save(out)
    assert (
        "Project handbook"
        in inspect_attachment(
            "notes.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            out.getvalue(),
        )[2]
    )
    pdf = PdfWriter()
    pdf.add_blank_page(width=100, height=100)
    out = BytesIO()
    pdf.write(out)
    assert inspect_attachment("empty.pdf", "application/pdf", out.getvalue())[3] == "no_text"
    with pytest.raises(ValueError):
        inspect_attachment("fake.png", "image/png", b"not an image")
    with pytest.raises(ValueError):
        inspect_attachment("photo.png", "image/jpeg", png())
    with pytest.raises(ValueError):
        inspect_attachment("bad.txt", "text/plain", b"abc\x00")
    with pytest.raises(ValueError):
        inspect_attachment("unsafe.exe", "application/octet-stream", b"MZ")
    with pytest.raises(ValueError):
        inspect_attachment("spoof.docx", "application/octet-stream", b"PKfake")
    with pytest.raises(ValueError):
        inspect_attachment("huge.txt", "text/plain", b"x" * (20 * 1024 * 1024 + 1))


def test_auth_file_rag_and_analytics_persist(tmp_path):
    path = tmp_path / "platform.db"
    app, local, cloud = make_app(path)
    with TestClient(app) as client:
        assert client.get("/api/conversations").status_code == 401
        a = register(client, "alice")
        b = register(client, "bob")
        assert (
            client.post(
                "/api/auth/login", json={"username": "alice", "password": "wrong"}
            ).status_code
            == 401
        )
        a_file = upload(
            client, a, "design.md", b"Project Aurora uses a blue bridge.", "text/markdown"
        )
        b_file = upload(
            client, b, "secret.txt", b"Project Aurora uses a green tunnel.", "text/plain"
        )
        assert client.get("/api/platform/files/" + a_file["id"], headers=b).status_code == 404
        assert client.delete("/api/platform/files/" + b_file["id"], headers=a).status_code == 404
        response = done(
            client.post(
                "/api/chat/stream",
                headers=a,
                json=payload(query="Explain Project Aurora", ids=[a_file["id"]]),
            )
        )
        assert response["route"]["provider"] == "local"
        assert local.received_images[-1] is False
        assert response["sources"][0]["file_id"] == a_file["id"]
        assert "blue bridge" in local.prompts[-1] and "green tunnel" not in local.prompts[-1]
        assert not cloud.prompts
        detail = client.get("/api/conversations/chat-1", headers=a).json()
        assert detail["messages"][0]["attachment_ids"] == [a_file["id"]]
        assert detail["expert_selection"]["mode"] == "auto"
        assert detail["image_data_url"] is None
        assert client.get("/api/conversations/chat-1", headers=b).status_code == 404
        assert client.post("/api/chat", headers=b, json=payload()).status_code == 404
        assert (
            client.post(
                "/api/chat", headers=b, json=payload(conversation="bob-chat", ids=[a_file["id"]])
            ).status_code
            == 404
        )
        assert client.get("/api/conversations", headers=b).json() == []
        assert client.get("/api/platform/analytics", headers=a).json()["requests"] == 1
        assert client.get("/api/platform/analytics", headers=b).json()["requests"] == 0
        assert (
            client.put(
                "/api/platform/settings", headers=a, json={"memory_enabled": True}
            ).status_code
            == 200
        )
        memory = client.post(
            "/api/platform/memories", headers=a, json={"text": "Aurora project uses Python"}
        )
        assert memory.status_code == 200
        memory_id = memory.json()["id"]
        assert (
            client.post(
                "/api/platform/memories", headers=a, json={"text": "password is example123"}
            ).status_code
            == 422
        )
        assert client.get("/api/platform/memories", headers=b).json() == []
        assert (
            client.post("/api/platform/files/" + a_file["id"] + "/reindex", headers=a).status_code
            == 200
        )
    app2, local2, _ = make_app(path)
    with TestClient(app2) as client:
        # Sessions, original files, FTS, history and analytics survive restart.
        assert client.get("/api/auth/session", headers=a).status_code == 200
        response = done(
            client.post(
                "/api/chat/stream", headers=a, json=payload(request="r2", query="Aurora project")
            )
        )
        assert response["sources"]
        assert "Aurora project uses Python" in local2.prompts[-1]
        assert any(t["stage"] == "memory_retrieval" for t in response["trace"])
        assert client.get("/api/platform/analytics", headers=a).json()["requests"] == 2
        assert client.delete("/api/platform/memories/" + memory_id, headers=a).status_code == 200
        assert client.delete("/api/platform/files/" + a_file["id"], headers=a).status_code == 200
        response = done(
            client.post("/api/chat/stream", headers=a, json=payload(request="r3", query="Aurora"))
        )
        assert not response["sources"]
        assert "USER-APPROVED MEMORY" not in local2.prompts[-1]
        assert client.post("/api/auth/logout", headers=a).status_code == 200
        assert client.get("/api/auth/session", headers=a).status_code == 401


def test_multi_image_followup_and_privacy():
    app, local, cloud = make_app()
    with TestClient(app) as client:
        a = register(client, "alice")
        files = [upload(client, a, f"image-{i}.png", png(), "image/png") for i in range(2)]
        ids = [file["id"] for file in files]
        response = done(
            client.post(
                "/api/chat/stream", headers=a, json=payload(query="Describe both images", ids=ids)
            )
        )
        assert local.received_images[-1]
        assert not cloud.prompts
        assert not response["region_summaries"]  # no fabricated regions against a composite
        assert (
            client.get("/api/platform/files/" + ids[0], headers=a)
            .json()["preview_url"]
            .startswith("data:image/png;base64,")
        )
        done(
            client.post(
                "/api/chat/stream",
                headers=a,
                json=payload(request="second", query="What about the first image?"),
            )
        )
        assert local.received_images[-1]
        assert (
            client.put(
                "/api/platform/settings", headers=a, json={"attachments_allowed": False}
            ).status_code
            == 200
        )
        assert client.post("/api/chat", headers=a, json=payload(ids=ids)).status_code == 403
        assert (
            client.post(
                "/api/platform/files", headers=a, files={"file": ("x.txt", b"x", "text/plain")}
            ).status_code
            == 403
        )
        done(
            client.post(
                "/api/chat/stream", headers=a, json=payload(request="third", query="Tell a joke")
            )
        )
        assert not local.received_images[-1]


def test_manual_contract_explicitly_unavailable_and_session_expiry():
    app, _, _ = make_app()
    with TestClient(app) as client:
        a = register(client, "alice")
        catalogue = client.get("/api/capabilities", headers=a).json()
        assert len(catalogue["experts"]) == 17 and not catalogue["manual_experts_available"]
        turn = payload()
        turn["expert_selection"] = {"mode": "manual", "expert_id": "code/python"}
        assert client.post("/api/chat/stream", headers=a, json=turn).status_code == 409
        with app.state.platform.lock, app.state.platform.db:
            row = app.state.platform.db.execute(
                "SELECT salt,password_hash FROM platform_users"
            ).fetchone()
            assert len(row["salt"]) == 16 and len(row["password_hash"]) == 64
            assert b"safe-test-passphrase" not in row["password_hash"]
            app.state.platform.db.execute("UPDATE platform_sessions SET expires=0")
        assert client.get("/api/auth/session", headers=a).status_code == 401


def test_legacy_migration_is_explicit_and_first_account_only():
    app, _, _ = make_app()
    db = app.state.orchestrator.conversations
    mir = MIR(
        request_id="old",
        image=ImageInfo(sha256="a" * 64, width=1, height=1),
        modalities=Modalities(text=1),
        primary_modality="text",
        overall_confidence=1,
    )
    db.save_capture("old-chat", "old-capture", mir, b"", "")
    with TestClient(app) as client:
        alice = register(client, "alice", claim=True)
        assert client.get("/api/conversations/old-chat", headers=alice).status_code == 200
        assert (
            client.post(
                "/api/auth/register",
                json={"username": "bob", "password": "safe-test-passphrase", "claim_legacy": True},
            ).status_code
            == 400
        )


def test_store_original_bytes_and_memory_isolation(tmp_path):
    conversations = ConversationStore(str(tmp_path / "data.db"))
    store = PlatformStore(conversations)
    token = owner.set("a")
    try:
        file = store.upload("test.txt", "text/plain", b"original data")
        assert store.file_row(file["id"])["original"] == b"original data"
        owner.set("b")
        with pytest.raises(LookupError):
            store.file_row(file["id"])
    finally:
        owner.reset(token)
        conversations.close()
