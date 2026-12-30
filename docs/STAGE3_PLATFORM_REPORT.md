# Stage 3 — Person 3: Platform implementation

Branch: `stage3-platform`  
Base: `origin/stage2-integration` at `c6cdb6f6bedf154dbc30cef1df61bd547db83e70`  
Scope: Independent platform work; no merges from other Stage 3 component branches.

## Implemented and integration status

| Requirement | Status | Implementation and limitations |
| --- | --- | --- |
| Text-only chat | Implemented | The chat can be opened from the widget without a screenshot. New authenticated chat IDs create empty textual context; no synthetic image pixels are sent. |
| Image attachments | Implemented, with bounded context | File picker, preview, removal, multiple files, image-only prompt, persistent originals and message references, follow-up vision/OCR context. Multiple images are combined into a labeled contact sheet for the existing single-image provider interface. Original files are not replaced. Up to six uploaded images are supported in a conversation; an existing screenshot can be included separately. GIF processing uses its first frame. |
| Generic attachments | Implemented | Validated files, safe names, size/status, original SQLite BLOB, UTF-8 extraction, PDF and DOCX extraction, message association, metadata and image preview in history. Uploaded source code is treated as data, not executed. |
| Manual expert selection | **Integration pending** | Auto and all 17 canonical expert IDs are represented, with per-conversation state, persistence contract, and both initial and follow-up request serialization. The frontend fetches `GET /api/capabilities` and has a development fallback. Stage 2 lacks an exclusive manual-routing contract: its capability reports `manual_experts_available: false`; manual options are disabled and the API explicitly rejects manual requests (409). Person 2 must expose and enforce exclusive expert routing before enabling it. No duplicate intelligent router was introduced. |
| Long-term conversational memory | Implemented (explicit, opt-in) | User-authorized durable facts/preferences, deterministic term relevance, controls to enable, inspect and delete; retrieved facts are identified in Show Process. No per-message LLM summarization, no automatic capture of sensitive facts. Automatic cross-chat summarization is deferred. |
| Local RAG | Implemented | SQLite FTS5/BM25; extracted chunks with file ID, filename and ordinal, top matching chunks injected as untrusted evidence, recent attachment prefixes for elliptical follow-ups, reference display, deletion, reindexing and owner scope. No paid embeddings. |
| Privacy controls | Implemented, heuristic | Authenticated user settings for cloud consent, attachment processing, and memory. Cloud consent defaults off. Existing perception privacy flags and conservative credential/PII scanning force local-only processing. The existing provider filtering/fallback applies the decision on both streaming and non-streaming paths. A provider named local with a non-loopback endpoint is treated as cloud. |
| Multimonitor | Implemented in native source; **native verification pending** | Enumerate display IDs, coordinate bounds, primary flag and scale; select a display from chat; capture and position overlay on that display; rectangle bounds use physical rendered-frame scaling and global origins, including negative x/y; fullscreen uses selected screen. Mocked Rust display-selection and coordinate tests are included but Cargo and physical displays were unavailable. |
| Persistent analytics | Implemented with limitations | SQLite request and provider-attempt events, successful/failed requests, provider failures including retries, average latency, daily history, expert/provider breakdown, actual provider-reported token totals when present, user-specific attempts today versus configured daily limits. Pricing is not configured so monetary cost remains null. Existing provider performance store/ranking remains intact. These are persistent usage counts, not a new cross-user hard budget-enforcement mechanism. |
| Local authentication and isolation | Implemented | Registration/login, salted scrypt hashes, random bearer tokens stored as hashes, 12-hour expiry, logout, server-side authorization, scoped conversations/files/memory/index/settings/analytics/progress. Native bridge keeps session token in process memory and adds it to API requests; desktop restart requires sign-in. |
| Region-level Show Process | Partial, integration-ready | Optional region summaries and global route retained. UI exposes factual supported fields (ID, bounds, modality/confidence, VDS, representation, expert, route, provider, status, latency and failure). Stage 2 supplies detected object metadata, not VDS or independent region execution; absent fields are omitted. Person 2 can populate the richer optional field. |
| Region overlays | Implemented for available region metadata | Scale normalized percentage bounds relative to original image dimensions; toggle, highlight, labels/confidence and selected-vs-detected style. Composite-image regions are intentionally not overlaid onto one unrelated original image. |
| XLSX/PPTX extraction | Deferred (optional) | Not supported in this branch; upload returns a clear unsupported-type error. |

## Setup and use

1. Check out `stage3-platform`. Install updated Python dependencies (`python -m pip install -e ".[dev]"`) and desktop npm dependencies (`npm ci` in `apps/desktop`).
2. Start the existing Stage 2 backend on loopback:
   `python -m uvicorn services.orchestrator.main:app --host 127.0.0.1 --port 8771`.
3. Start the Tauri desktop using `npm run tauri:dev` from `apps/desktop`. Register a local account in the chat window, or sign in. Right-click the floating widget and choose New Chat for text-only chat.
4. Leave Cloud processing off for local-only usage; configure a loopback local provider first. Enable Allow cloud providers in the privacy panel only if you permit sending eligible context to a configured cloud provider.
5. Attach files with the paperclip. Open Privacy, knowledge & usage to inspect indexed files, explicitly save project facts/preferences, and review scoped usage. Display selection is in the chat header; choose an enumerated display, then capture a rectangle or fullscreen.

## Data migrations and retention

The platform uses the configured `conversation_db_path` SQLite database and FTS5 (Python SQLite must include FTS5). The migration adds `owner_id` and `expert_selection` to conversations and `attachment_ids` to messages. Existing rows receive the reserved `legacy` owner and Auto expert. Only the first local registration can explicitly opt to claim this legacy history. If not claimed, history remains preserved but inaccessible to ordinary accounts; back up the DB before migration. No destructive reset or deletion of legacy conversations occurs.

New tables: `platform_users`, `platform_sessions`, `platform_settings`, `platform_files`, `platform_chunks` (FTS5), `platform_memories`, `platform_usage`, `platform_provider_attempts`. Original uploads, extracted text and metadata are persisted with an authenticated owner. Removing a draft before send doesn't upload it; a file already uploaded during a failed turn may remain in the knowledge-file list and can be deleted. Deleting a stored attachment removes its indexed chunks and original BLOB; historical message references show deleted/unavailable. A previously generated answer can still contain text from a removed source. No automatic conversation expiry is introduced.

Settings and platform usage are scoped to accounts. OS-level capture shortcut and pause behavior are application/device controls, not account preferences. Provider availability/configuration and existing provider performance are shared infrastructure, while user-specific usage is separately scoped.

## Attachment and retrieval limits

- At most six attachments per message; each file up to 20 MiB. Previously uploaded image context per chat is also limited to six images; start a new chat or delete an image to exceed that limit. Existing captured screenshot context may be included in addition.
- Common image formats: PNG, JPEG, WebP, GIF (first frame for inference). Decode/verify signatures and MIME using Pillow; limit upload image size to 24 megapixels. Single attached images are capped at 2048 pixels on either axis for inference, and multiple images are downscaled to labeled tiles; original bytes and history previews remain stored. Visual fidelity may be lower for dense screenshots when a contact sheet is used.
- PDF (up to 200 pages, non-encrypted, extraction only, no embedded scripts); DOCX (bounded ZIP entry count/decompressed size); text/Markdown/CSV and common source-code extensions validated as UTF-8, no binary/executable support. Scanned PDFs without embedded text report `no_text`; OCR of PDF pages is deferred. Text extraction is capped at 160,000 characters per file; truncated status is exposed.
- Text chunks use 1,000-character stride and 1,200-character windows (overlap); up to five BM25 matches plus bounded first chunks of current/recent attached documents. Source references identify *context supplied*, not independent verification of every generated claim. Deleted sources are not retrieved. No-match retrieval does not create a fabricated source.
- Explicit memory entries are limited to 1,000 characters. Memory is opt-in, uses keyword overlap and rejects apparent secret/PII patterns. It is not a semantic embedding system or automatic conversation summarizer.

## Security boundaries and limitations

This is **local-first desktop authentication**, not production-grade remote identity management. Keep the backend on loopback; do not expose it to a public network. Passwords use scrypt with a random 16-byte salt; sessions use 256-bit random tokens with hashed storage and 12-hour expiry. The frontend never sends trusted user IDs. Anonymous health provides connectivity/capability information but no per-user usage. Registration is designed for a trusted local device; no MFA, remote identity recovery, persistent brute-force throttling, OS keychain, encrypted-at-rest SQLite, or hardened multi-tenant service deployment is included. Local filesystem administrators can read the database, and privacy scanning is heuristic, not a guarantee of detection. No raw prompts, upload bodies, image pixels or secrets are stored in analytics; saved conversations, attachments and approved memory are intentionally persisted locally. Existing deterministic tools remain in their existing sandbox/validation boundaries, and extracted file content is not executed. File parsing uses library validation and size caps but is not an isolated untrusted-document sandbox. Do not open unfamiliar attachments on an exposed service.

The authenticated server enforces cloud/attachment permissions; a frontend setting alone does not authorize cloud use. In-flight requests use their request-time settings. Explicit API TestClient compatibility mode is `create_app(service, require_auth=False)`; the production app requires auth by default.

Usage records count accepted model turns and observed provider attempts. Input rejections and unauthorized requests are not charged as model usage. Provider retry/failure events are counted separately; if a transport reports token usage it is recorded, otherwise unknown. Partial token totals are labeled reported tokens with reporting-attempt count. No pricing is fabricated.

## API and Person 1 / Person 2 integration

- `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/session`, `POST /api/auth/logout`.
- `GET /api/capabilities` returns the fallback expert catalogue and manual availability. Canonical leaf IDs match the existing Stage 2 execution registry. Replace or adapt the fallback when Person 2 supplies the final catalogue; avoid two endpoint definitions. Preserve `expert_selection: {mode, expert_id}` on both analyze and chat, including streaming, and enforce a single exclusive expert. The platform deliberately rejects manual selection until this is possible.
- `GET/PUT /api/platform/settings`; `POST/GET /api/platform/files` (multipart POST), `GET/DELETE /api/platform/files/{id}`, `POST /api/platform/files/{id}/reindex`; memory list/create/delete; `GET /api/platform/analytics`.
- Existing analyze, chat, stream, progress and conversation endpoints retain their route shapes; authenticated payloads add `attachment_ids` and `expert_selection`. Following chat may initialize a new text conversation. Optional response fields `sources` and `region_summaries` are passed through the native bridge. Person 2 can supply richer structured region fields; no hidden reasoning or invented per-region execution is displayed. Person 1 privacy flags continue through the current MIR and additionally force local-only when present.
- Changes to `contracts/models.py` and `service.py` are limited to platform data and necessary request/prompt/stream/privacy plumbing, including fixing streaming local results so they persist and return a final typed response. Routing and perception implementations are otherwise not replaced.

## Verification

- Final backend full suite: **230 passed, 4 skipped** (including six new platform tests). The first full run had one environment-related SOCKS proxy failure in a loopback-provider test; corrected by disabling environment proxy use for actual local providers. The subsequent full run passed.
- Final targeted run: **40 passed**. Verification includes validated PNG/JPEG/WebP/GIF and spoofed/corrupted/oversized/unsupported uploads, DOCX/blank PDF/CSV extraction, stored originals, file authorization, multiple images and follow-up visual context, text-only streaming, attachment history, FTS retrieval/deletion/reindex, memory persistence/deletion, explicit migration, hashed credentials/session expiry/logout, cloud-disabled processing and persistent analytics. Providers are deterministic mocks, not paid model calls.
- Desktop TypeScript type checking, ESLint, Vitest (**24 tests across five files**), and Vite production frontend build executed successfully. Region coordinate scaling, attachment-only turns, conversation-level expert state and restore/reset, existing streaming and trace regressions covered by tests.
- Ruff lint/format checked on changed Python implementation and platform test modules.
- Cargo check attempted: `cargo: command not found` in the available Linux environment. Rust tests and native Tauri compilation were **not executed**; real multi-monitor capture, mixed-DPI behavior, Windows build and physical desktop UI need verification on a Tauri-enabled machine. No claim of deployed native binary or physical hardware testing.
- Existing perception/provider integration tests that require unavailable assets/services may skip; no live cloud provider was invoked by the new tests. See actual test output for counts.

## Integration sign-off

Before declaring Stage 3 fully complete, merge/integrate Person 1's region/privacy fields and Person 2's exclusive routing/capabilities and region-summary contract; enable manual selection only after end-to-end exclusivity testing. Run `cargo check`, `cargo test` and capture tests on a Windows system with two displays of different resolution/scaling and negative origins, then verify the native login/upload/streaming path with a configured local model.
