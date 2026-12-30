import base64
import json

from fastapi.testclient import TestClient

from contracts.models import MIR, ImageInfo, Modalities, OCRResult
from services.orchestrator.main import create_app
from services.orchestrator.perception import MockPerceptionAdapter, RealPerceptionAdapter
from services.orchestrator.providers.mock import MockProvider
from services.orchestrator.providers.registry import ProviderRegistry
from services.orchestrator.routing import RuleRouter, UnifiedTaskRouter
from services.orchestrator.service import Orchestrator

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9ZlHYAAAAASUVORK5CYII="
)


def test_api_contract_health_providers_and_analyze() -> None:
    mir = MIR(
        request_id="seed",
        image=ImageInfo(sha256="a" * 64, width=10, height=10),
        modalities=Modalities(text=0.98),
        primary_modality="text",
        ocr=OCRResult(text="Hello", confidence=0.98),
        overall_confidence=0.98,
    )
    service = Orchestrator(
        MockPerceptionAdapter(mir),
        RuleRouter(),
        ProviderRegistry([MockProvider(name="local", response="Hello explained")]),
    )
    client = TestClient(create_app(service, require_auth=False))

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["perception"]["mode"] == "mock"

    providers = client.get("/api/providers")
    assert providers.status_code == 200
    assert "api_key" not in json.dumps(providers.json()).lower()

    payload = {"request_id": "api-1", "query": "Explain this", "context": {}}
    response = client.post(
        "/api/analyze",
        files={"image": ("capture.png", PNG, "image/png")},
        data={"payload_json": json.dumps(payload)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["request_id"] == "api-1"
    assert body["route"]["expert"] == "text-expert"
    assert body["metrics"]["cloud_image_uploaded"] is False
    progress = client.get("/api/progress/api-1")
    assert progress.status_code == 200
    snapshot = progress.json()
    assert snapshot["complete"] is True
    assert [event["stage"] for event in snapshot["events"]] == [
        "capture_received",
        "perception",
        "mir",
        "intent",
        "routing",
        "provider",
        "provider",
        "validation",
    ]


def test_direct_ocr_and_streaming_endpoint_use_no_provider() -> None:
    mir = MIR(
        request_id="seed",
        image=ImageInfo(sha256="a" * 64, width=10, height=10),
        modalities=Modalities(text=0.98),
        primary_modality="text",
        ocr=OCRResult(text="Exact local OCR", confidence=0.98),
        overall_confidence=0.98,
    )
    provider = MockProvider(name="local", response="must not be called")
    service = Orchestrator(MockPerceptionAdapter(mir), RuleRouter(), ProviderRegistry([provider]))
    client = TestClient(create_app(service, require_auth=False))
    payload = {
        "request_id": "direct-ocr",
        "query": "Extract text",
        "context": {},
        "route_decision": {
            "expert": "text",
            "leaf_route": "text/general",
            "execution_mode": "direct",
            "requested_tool": "return_ocr",
        },
    }
    response = client.post(
        "/api/analyze/stream",
        files={"image": ("capture.png", PNG, "image/png")},
        data={"payload_json": json.dumps(payload)},
    )
    assert response.status_code == 200
    assert "event: start" in response.text
    assert "event: direct_result" in response.text
    assert "Exact local OCR" in response.text
    assert '"api_calls":0' in response.text
    assert provider.stats.session_requests == 0


def test_streamed_stage2_response_preserves_leaf_and_prefers_cloud() -> None:
    mir = MIR(
        request_id="seed",
        image=ImageInfo(sha256="a" * 64, width=100, height=50),
        modalities=Modalities(text=0.98),
        primary_modality="text",
        ocr=OCRResult(
            text="Biology studies living organisms, cells, genes, heredity and evolution.",
            confidence=0.98,
        ),
        overall_confidence=0.98,
    )
    service = Orchestrator(
        MockPerceptionAdapter(mir),
        UnifiedTaskRouter(),
        ProviderRegistry(
            [
                MockProvider(name="local", response="local answer"),
                MockProvider(name="nvidia-general-agent", response="cloud answer"),
            ]
        ),
    )
    response = TestClient(create_app(service, require_auth=False)).post(
        "/api/analyze/stream",
        files={"image": ("capture.png", PNG, "image/png")},
        data={
            "payload_json": json.dumps(
                {"request_id": "stage2-stream", "query": "Explain this", "context": {}}
            )
        },
    )
    payloads = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    done = next(payload for payload in payloads if payload["type"] == "done")
    route = done["response"]["route"]
    assert route["leaf_route"] == "text/biomedical"
    assert route["expert"] == "text-expert"
    assert route["provider"] == "nvidia-general-agent"
    assert route["execution_mode"] == "cloud_text"


def test_api_rejects_non_image_upload() -> None:
    service = Orchestrator(
        MockPerceptionAdapter(),
        RuleRouter(),
        ProviderRegistry([MockProvider(name="local")]),
    )
    response = TestClient(create_app(service, require_auth=False)).post(
        "/api/analyze",
        files={"image": ("capture.txt", b"text", "text/plain")},
        data={"payload_json": '{"request_id":"api-2","query":"Explain","context":{}}'},
    )
    assert response.status_code == 415


def test_api_rejects_spoofed_or_corrupt_image_content() -> None:
    service = Orchestrator(
        MockPerceptionAdapter(),
        RuleRouter(),
        ProviderRegistry([MockProvider(name="local")]),
    )
    client = TestClient(create_app(service, require_auth=False))
    payload = '{"request_id":"bad-image","query":"Explain","context":{}}'
    response = client.post(
        "/api/analyze",
        files={"image": ("capture.png", b"not an image", "image/png")},
        data={"payload_json": payload},
    )
    assert response.status_code == 422
    assert "malformed image" in response.json()["detail"]


def test_analyze_input_contract_errors_and_nullable_query() -> None:
    service = Orchestrator(
        MockPerceptionAdapter(),
        RuleRouter(),
        ProviderRegistry([MockProvider(name="local")]),
    )
    client = TestClient(create_app(service, require_auth=False))

    missing_image = client.post("/api/analyze", data={"payload_json": "{}"})
    malformed_json = client.post(
        "/api/analyze",
        files={"image": ("capture.png", PNG, "image/png")},
        data={"payload_json": "{"},
    )
    invalid_types = client.post(
        "/api/analyze",
        files={"image": ("capture.png", PNG, "image/png")},
        data={"payload_json": json.dumps({"request_id": [], "context": {}})},
    )
    nullable_query = client.post(
        "/api/analyze",
        files={"image": ("capture.png", PNG, "image/png")},
        data={"payload_json": json.dumps({"request_id": "nullable", "query": None})},
    )

    assert missing_image.status_code == 422
    assert malformed_json.status_code == 422
    assert invalid_types.status_code == 422
    assert nullable_query.status_code == 200
    assert nullable_query.json()["route"]["intent"] == "suggest"
    assert nullable_query.json()["metrics"]["api_calls"] == 0


def test_no_provider_is_a_controlled_failure() -> None:
    service = Orchestrator(MockPerceptionAdapter(), RuleRouter(), ProviderRegistry([]))
    with TestClient(create_app(service, require_auth=False), raise_server_exceptions=False) as client:
        response = client.post(
            "/api/analyze",
            files={"image": ("capture.png", PNG, "image/png")},
            data={"payload_json": json.dumps({"request_id": "none", "query": "Explain"})},
        )
    assert response.status_code == 503
    assert response.json()["detail"] == "No configured, available provider supports this route"


def test_missing_real_perception_returns_controlled_503() -> None:
    service = Orchestrator(
        RealPerceptionAdapter("module_that_does_not_exist"), RuleRouter(), ProviderRegistry([])
    )
    response = TestClient(create_app(service, require_auth=False)).post(
        "/api/analyze",
        files={"image": ("capture.png", PNG, "image/png")},
        data={"payload_json": json.dumps({"request_id": "no-perception", "query": None})},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Real perception module 'module_that_does_not_exist' is not available"
    )


def test_upload_size_limit_is_enforced(monkeypatch) -> None:
    from services.orchestrator import main as main_module

    monkeypatch.setattr(main_module, "MAX_IMAGE_BYTES", 8)
    service = Orchestrator(MockPerceptionAdapter(), RuleRouter(), ProviderRegistry([]))
    response = TestClient(create_app(service, require_auth=False)).post(
        "/api/analyze",
        files={"image": ("capture.png", PNG, "image/png")},
        data={"payload_json": json.dumps({"request_id": "large", "query": None})},
    )
    assert response.status_code == 413


def test_complete_code_flow_preserves_original_image_with_extracted_text() -> None:
    code = "arr = [1, 2, 3]\nprint(arr[4])"
    mir = MIR(
        request_id="original",
        image=ImageInfo(sha256="a" * 64, width=100, height=100),
        modalities=Modalities(code=0.98, text=0.9),
        primary_modality="code",
        ocr=OCRResult(text=code, confidence=0.98),
        visual_required=False,
        overall_confidence=0.98,
    )
    provider = MockProvider(name="local", response="IndexError: index 4 is out of range.")
    service = Orchestrator(MockPerceptionAdapter(mir), RuleRouter(), ProviderRegistry([provider]))
    response = TestClient(create_app(service, require_auth=False)).post(
        "/api/analyze",
        files={"image": ("code.png", PNG, "image/png")},
        data={
            "payload_json": json.dumps(
                {"request_id": "code-e2e", "query": "Why is this failing?", "context": {}}
            )
        },
    )
    body = response.json()
    assert response.status_code == 200
    assert body["request_id"] == "code-e2e"
    assert body["route"]["intent"] == "debug"
    assert body["route"]["expert"] == "code-expert"
    assert body["metrics"]["cloud_image_uploaded"] is False
    assert provider.received_images == [True]
    assert code in provider.prompts[0]


def test_follow_up_api_reuses_conversation_and_exposes_history() -> None:
    mir = MIR(
        request_id="original",
        image=ImageInfo(sha256="a" * 64, width=100, height=100),
        modalities=Modalities(text=0.98),
        primary_modality="text",
        ocr=OCRResult(text="The capital of France is Paris.", confidence=0.98),
        overall_confidence=0.98,
    )
    provider = MockProvider(name="local", response="Paris is the capital of France.")
    service = Orchestrator(MockPerceptionAdapter(mir), RuleRouter(), ProviderRegistry([provider]))
    client = TestClient(create_app(service, require_auth=False))
    first = client.post(
        "/api/analyze",
        files={"image": ("text.png", PNG, "image/png")},
        data={
            "payload_json": json.dumps(
                {
                    "request_id": "text-first",
                    "conversation_id": "text-conversation",
                    "query": "Explain this.",
                    "context": {},
                }
            )
        },
    )
    second = client.post(
        "/api/chat",
        json={
            "request_id": "text-second",
            "conversation_id": "text-conversation",
            "query": "Which country is that city in?",
            "context": {},
        },
    )
    history = client.get("/api/conversations/text-conversation")

    assert first.status_code == second.status_code == history.status_code == 200
    assert second.json()["conversation_id"] == "text-conversation"
    assert second.json()["metrics"]["perception_ms"] == 0
    assert second.json()["trace"][0]["stage"] == "context_reused"
    assert "Explain this." in provider.prompts[1]
    assert len(history.json()["messages"]) == 4
    assert history.json()["messages"][1]["response"]["trace"][0]["stage"] == "capture_received"
    assert history.json()["messages"][3]["response"]["trace"][0]["stage"] == "context_reused"
