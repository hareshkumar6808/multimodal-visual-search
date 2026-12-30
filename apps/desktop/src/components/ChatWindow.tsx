import { FormEvent, useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  History,
  MessageSquarePlus,
  Paperclip,
  Settings,
  RotateCcw,
  Sparkles,
  X,
} from "lucide-react";
import { APP_CONFIG } from "../config/app";
import {
  appendPendingTurn,
  appendAssistantDelta,
  canSend,
  completeAssistantStream,
  conversationFromCapture,
  emptyConversation,
  interruptAssistant,
  removeDraftAttachment,
  resolveAssistant,
  restoreConversation,
  retryAssistant,
  setExpertSelection,
  type Attachment,
  updateAssistantProgress,
  type ConversationState,
} from "../conversationState";
import {
  analyzeCapture,
  BackendUnavailableError,
  BackendRequestError,
  fileDataUrl,
  platformRequest,
  uploadAttachment,
  getConversation,
  getAnalysisProgress,
  listConversations,
  ProviderUnavailableError,
  streamConversation,
} from "../services/backendClient";
import { desktopBridge } from "../services/desktopBridge";
import type { CaptureContext, ConversationSummary, DisplayInfo, ExpertCatalogue, FileMetadata, PrivacySettings } from "../types/api";
import { TracePanel } from "./TracePanel";
import { LiveProgress } from "./LiveProgress";
import { MarkdownAnswer } from "./MarkdownAnswer";
import { PlatformPanel } from "./PlatformPanel";

const fallbackContext: CaptureContext = {
  active_app: null,
  window_title: null,
  selection_mode: "rectangle",
  bounds: { x: 0, y: 0, width: 1, height: 1 },
};

function newId() {
  return crypto.randomUUID();
}

function delay(milliseconds: number) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

export function ChatWindow({ captureId, logout }: { captureId: string | null; logout: () => Promise<void> }) {
  const [state, setState] = useState<ConversationState>(() => emptyConversation(newId()));
  const [query, setQuery] = useState("");
  const [processingId, setProcessingId] = useState<string | null>(null);
  const [backendStatus, setBackendStatus] = useState<"connecting" | "connected" | "disconnected">("connecting");
  const [aiProvider, setAiProvider] = useState<string | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [history, setHistory] = useState<ConversationSummary[]>([]);
  const [preview, setPreview] = useState<string | null>(null);
  const [catalogue, setCatalogue] = useState<ExpertCatalogue>({ experts: [
    {id:"text/general",label:"Text Expert"},{id:"code/general",label:"Code Expert"},{id:"code/python",label:"Python Expert"},
    {id:"code/java",label:"Java Expert"},{id:"code/sql",label:"SQL Expert"},{id:"math/general",label:"Math Expert"},
    {id:"math/algebra",label:"Algebra Expert"},{id:"math/geometry",label:"Geometry Expert"},{id:"math/probability",label:"Probability Expert"},
    {id:"table/general",label:"Table Expert"},{id:"chart/general",label:"Chart Expert"},{id:"vision/general",label:"Vision Expert"},
    {id:"ui/general",label:"UI Expert"},{id:"text/biomedical",label:"Biomedical Expert"},{id:"text/legal",label:"Legal Expert"},
    {id:"text/finance",label:"Finance Expert"},{id:"general/general",label:"General Expert"},
  ], manual_experts_available: false });
  const [settings, setSettings] = useState<PrivacySettings>({cloud_allowed:false, attachments_allowed:true, memory_enabled:false});
  const [panelOpen, setPanelOpen] = useState(false);
  const [displays, setDisplays] = useState<DisplayInfo[]>([]);
  const [monitor, setMonitor] = useState<number | undefined>();
  const [notice, setNotice] = useState("");
  const [picking, setPicking] = useState(false);
  const filePicker = useRef<HTMLInputElement>(null);
  const seenCapture = useRef<string | null>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    void platformRequest<ExpertCatalogue>("GET", "/api/capabilities").then(setCatalogue).catch(() => undefined);
    void platformRequest<PrivacySettings>("GET", "/api/platform/settings").then(setSettings).catch(() => undefined);
    void desktopBridge.listDisplays().then(setDisplays).catch(() => undefined);
  }, []);
  async function pickFiles(files: FileList | null) {
    if (!files) return;
    setPicking(true);
    setNotice("");
    try {
      const incoming = Array.from(files);
      if (incoming.length + state.draftFiles.length + Number(Boolean(state.draftAttachment)) > 6) {
        throw new Error("Attach at most six files per message.");
      }
      if (incoming.some((file) => !file.size || file.size > 20 * 1024 * 1024)) {
        throw new Error("Each attachment must be between 1 byte and 20 MiB.");
      }
      const attachments: Attachment[] = await Promise.all(incoming.map(async (file) => ({
        id: newId(), type: file.type.startsWith("image/") ? "image" : "file",
        previewUrl: file.type.startsWith("image/") ? await fileDataUrl(file) : "",
        filename: file.name, size: file.size, file,
      })));
      setState((current) => ({ ...current, draftFiles: [...current.draftFiles, ...attachments] }));
    } catch (error) {
      setNotice(error instanceof Error ? error.message : String(error));
    } finally { setPicking(false); if (filePicker.current) filePicker.current.value = ""; }
  }
  const timeline = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);
  const streamAbort = useRef<AbortController | null>(null);

  useEffect(() => () => streamAbort.current?.abort(), []);

  useEffect(() => {
    if (!captureId || captureId === seenCapture.current) return;
    seenCapture.current = captureId;
    streamAbort.current?.abort();
    void desktopBridge.getCapture(captureId)
      .then((capture) => {
        setState(conversationFromCapture(newId(), capture, newId()));
        setQuery("");
        setProcessingId(null);
        setHistoryOpen(false);
        stickToBottom.current = true;
        void desktopBridge.markCaptureDelivered(resultCaptureId(capture));
      })
      .catch(() => undefined);
  }, [captureId]);

  useEffect(() => input.current?.focus(), [state.draftAttachment]);

  useEffect(() => {
    if (!stickToBottom.current) return;
    timeline.current?.scrollTo({ top: timeline.current.scrollHeight, behavior: "smooth" });
  }, [state.conversation.messages]);

  useEffect(() => {
    let active = true;
    let checking = false;
    const checkHealth = async () => {
      if (checking) return;
      checking = true;
      try {
        const health = await desktopBridge.checkBackendHealth();
        if (active) {
          setBackendStatus(health.connected ? "connected" : "disconnected");
          setAiProvider(health.provider);
        }
      } catch {
        if (active) setBackendStatus("disconnected");
      } finally {
        checking = false;
      }
    };
    void checkHealth();
    const interval = window.setInterval(() => void checkHealth(), 5_000);
    window.addEventListener("focus", checkHealth);
    return () => {
      active = false;
      window.clearInterval(interval);
      window.removeEventListener("focus", checkHealth);
    };
  }, []);

  async function refreshHistory() {
    try {
      setHistory(await listConversations());
    } catch {
      setHistory([]);
    }
  }

  async function toggleHistory() {
    const opening = !historyOpen;
    setHistoryOpen(opening);
    if (opening) await refreshHistory();
  }

  async function openConversation(conversationId: string) {
    const detail = await getConversation(conversationId);
    const ids = [...new Set(detail.messages.flatMap((message) => message.attachment_ids ?? []))];
    const entries = await Promise.all(ids.map(async (id) => {
      try { return [id, await platformRequest<FileMetadata>("GET", "/api/platform/files/" + id)] as const; }
      catch { return null; }
    }));
    setState(restoreConversation(detail, Object.fromEntries(entries.filter((entry) => entry !== null))));
    setQuery("");
    setHistoryOpen(false);
    setProcessingId(null);
    stickToBottom.current = true;
  }

  async function executeTurn(
    snapshot: ConversationState,
    text: string,
    assistantId: string,
    attachments: Attachment[],
  ) {
    setProcessingId(assistantId);
    const requestId = newId();
    let polling = true;
    setState((current) => updateAssistantProgress(current, assistantId, [{
      stage: "request",
      status: "running",
      message: "Preparing conversation and attachments",
    }]));
    void (async () => {
      while (polling) {
        try {
          const progress = await getAnalysisProgress(requestId);
          if (progress.events.length) {
            setState((current) => updateAssistantProgress(current, assistantId, progress.events));
          }
          if (progress.complete) break;
        } catch {
          // The main request owns error handling; progress is best effort during startup.
        }
        await delay(250);
      }
    })();
    try {
      const context = snapshot.capture?.payload.context ?? fallbackContext;
      const capture = attachments.find((attachment) => attachment.captureId);
      const mixedImages = Boolean(capture && attachments.some((attachment) => !attachment.captureId && attachment.type === "image"));
      const uploaded: FileMetadata[] = [];
      for (const attachment of attachments) {
        if (attachment.metadata) uploaded.push(attachment.metadata);
        else if (attachment.file) uploaded.push(await uploadAttachment(attachment.file));
        else if (mixedImages && attachment.captureId) {
          const data = atob(attachment.previewUrl.split(",", 2)[1]);
          const bytes = Uint8Array.from(data, (char) => char.charCodeAt(0));
          uploaded.push(await uploadAttachment(new File([bytes], "capture.png", { type: "image/png" })));
        }
      }
      // Keep server IDs with the sent files so retries do not upload the same originals again.
      let uploadedIndex = 0;
      const sentAttachments = attachments.map((attachment) => {
        if (attachment.file || attachment.metadata || (mixedImages && attachment.captureId)) {
          const metadata = uploaded[uploadedIndex++];
          return { ...attachment, metadata };
        }
        return attachment;
      });
      setState((current) => {
        const assistantIndex = current.conversation.messages.findIndex((message) => message.id === assistantId);
        return { ...current, conversation: { ...current.conversation, messages: current.conversation.messages.map((message, index) =>
          index === assistantIndex-1 ? { ...message, attachments: sentAttachments } : message) } };
      });
      const common = {
        request_id: requestId, conversation_id: snapshot.conversation.id, context,
        expert_selection: snapshot.conversation.expertSelection,
        attachment_ids: uploaded.map((file) => file.id),
      };
      if (!capture || mixedImages) {
        const controller = new AbortController();
        streamAbort.current = controller;
        await streamConversation({ ...common, query: text || "Describe the attached content." }, (event) => {
          if (event.type === "delta" || event.type === "direct_result" || event.type === "tool_result") {
            setState((current) => appendAssistantDelta(current, assistantId, event.text ?? ""));
          } else if (event.type === "done") {
            setState((current) => event.response ? resolveAssistant(current, assistantId, event.response)
              : completeAssistantStream(current, assistantId));
          } else if (event.type === "error") {
            setState((current) => interruptAssistant(current, assistantId, event.message ?? "Stream interrupted.", event.partial_text));
          }
        }, controller.signal);
        streamAbort.current = null;
        setBackendStatus("connected");
        void refreshHistory();
        return;
      }
      const response = await analyzeCapture(capture.captureId!, { ...common, query: text || null }, (event) => {
        if (event.type === "delta" || event.type === "direct_result" || event.type === "tool_result") {
          setState((current) => appendAssistantDelta(current, assistantId, event.text ?? ""));
        }
      });
      setState((current) => resolveAssistant(current, assistantId, response));
      setBackendStatus("connected");
      setAiProvider(response.route.provider ?? aiProvider);
      void refreshHistory();
    } catch (reason) {
      const requestError = reason instanceof Error ? reason : new Error(String(reason));
      setState((current) => interruptAssistant(current, assistantId, requestError.message));
      if (requestError instanceof BackendRequestError && requestError.status === 401) {
        setNotice("Session expired. Sign out and sign in again.");
      }
      setBackendStatus(requestError instanceof BackendUnavailableError ? "disconnected" : "connected");
      if (requestError instanceof ProviderUnavailableError) setAiProvider(null);
    } finally {
      polling = false;
      setProcessingId((current) => current === assistantId ? null : current);
    }
  }

  async function submit(event?: FormEvent, action?: string) {
    event?.preventDefault();
    const text = (action ?? query).trim();
    if (picking || !canSend(state, text, processingId !== null)) return;
    const attachments = [...(state.draftAttachment ? [state.draftAttachment] : []), ...state.draftFiles];
    const assistantId = newId();
    const snapshot = state;
    setState(appendPendingTurn(state, text, newId(), assistantId));
    setQuery("");
    stickToBottom.current = true;
    await executeTurn(snapshot, text, assistantId, attachments);
  }

  async function retry(messageId: string) {
    const index = state.conversation.messages.findIndex((message) => message.id === messageId);
    const user = index > 0 ? state.conversation.messages[index - 1] : undefined;
    if (!user || user.role !== "user" || processingId) return;
    setState(retryAssistant(state, messageId));
    await executeTurn(state, user.content, messageId, user.attachments ?? []);
  }

  function startNewChat() {
    streamAbort.current?.abort();
    streamAbort.current = null;
    setState(emptyConversation(newId()));
    setQuery("");
    setProcessingId(null);
    setHistoryOpen(false);
  }

  return (
    <main className="chat-shell">
      <header className="chat-header">
        <div className="app-mark"><Sparkles /></div>
        <div><strong>Visual Search</strong><small>Multimodal conversation</small></div>
        <div className="service-statuses">
          <span className={`backend-status ${backendStatus}`}>Backend: {backendStatus}</span>
          <span className={`ai-status ${aiProvider ? "ready" : "unavailable"}`}>
            AI: {aiProvider ? `${aiProvider} ready` : "not configured"}
          </span>
        </div>
        <button className="secondary icon-button" title="Privacy and usage" onClick={() => setPanelOpen(!panelOpen)}><Settings /></button>
        <button className="secondary icon-button" title="History" disabled={Boolean(processingId)} onClick={() => void toggleHistory()}><History /></button>
        <button className="secondary icon-button" title="New chat" disabled={Boolean(processingId)} onClick={startNewChat}><MessageSquarePlus /></button>
        <button className="secondary icon-button" title="New capture" disabled={Boolean(processingId)} onClick={() => void desktopBridge.beginRectangleCapture(monitor).catch((error: unknown) => setNotice(String(error)))}><RotateCcw /></button>
      </header>

      <div className="platform-toolbar">
        <label>Display <select value={monitor ?? ""} onChange={(e) => setMonitor(e.target.value ? Number(e.target.value) : undefined)}>
          <option value="">Primary</option>{displays.map((d) => <option key={d.id} value={d.id}>Display {d.id} ({d.bounds.width}×{d.bounds.height})</option>)}
        </select></label>
        <button className="secondary" disabled={Boolean(processingId)} onClick={() => void logout().catch((error: Error) => setNotice(error.message))}>Sign out</button>
      </div>
      {panelOpen && <PlatformPanel close={() => setPanelOpen(false)} settings={settings} setSettings={setSettings}/>}
      {notice && <p role="alert" className="platform-error">{notice}</p>}
      {historyOpen && (
        <aside className="history-drawer" aria-label="Conversation history">
          <strong>Previous conversations</strong>
          {history.length === 0 && <small>No saved conversations yet.</small>}
          {history.map((item) => (
            <button key={item.id} onClick={() => void openConversation(item.id)}>
              <span>{item.title}</span><small>{item.primary_modality}</small>
            </button>
          ))}
        </aside>
      )}

      <section
        className="chat-body conversation-timeline"
        ref={timeline}
        onScroll={(event) => {
          const element = event.currentTarget;
          stickToBottom.current = element.scrollHeight - element.scrollTop - element.clientHeight < 80;
        }}
      >
        {state.conversation.messages.length === 0 && (
          <section className="empty-chat">
            <Sparkles />
            <strong>{state.draftAttachment ? "Screenshot ready" : "Start a conversation"}</strong>
            <p>{state.draftAttachment ? "Ask anything about the selected content, or send the image by itself." : "Ask a question, attach a file, or capture your screen."}</p>
            {state.draftAttachment && (
              <div className="suggestions" aria-label="Suggested actions">
                <div>{APP_CONFIG.suggestedActions.map((action) => <button key={action} onClick={() => void submit(undefined, action)}>{action}</button>)}</div>
              </div>
            )}
          </section>
        )}

        {state.conversation.messages.map((message, index) => (
          <article className={`chat-message ${message.role} ${message.status ?? "complete"}`} key={message.id}>
            <span className="message-role">{message.role}</span>
            <div className="message-bubble">
              {message.attachments?.map((attachment) => (
                attachment.type === "image" && attachment.previewUrl
                  ? <button className="sent-image" key={attachment.id} onClick={() => setPreview(attachment.previewUrl)}>
                      <img src={attachment.previewUrl} alt={attachment.filename ?? "Captured screenshot"} /></button>
                  : <div className="file-chip" key={attachment.id}>{attachment.filename ?? "Attachment"} <small>{attachment.size != null ? (attachment.size/1024).toFixed(1) + " KB" : ""} {attachment.metadata?.status}</small></div>
              ))}
              {message.status === "sending" ? (
                message.content
                  ? <div aria-live="polite"><MarkdownAnswer>{message.content}</MarkdownAnswer></div>
                  : <LiveProgress events={message.progress ?? []} />
              ) : (
                message.content && (
                  message.role === "assistant"
                    ? <MarkdownAnswer>{message.content}</MarkdownAnswer>
                    : <p>{message.content}</p>
                )
              )}
              {message.status === "error" && (
                <div className="message-error"><small>{message.error}</small><button onClick={() => void retry(message.id)}>Retry</button></div>
              )}
              {message.response && <TracePanel response={message.response} imageUrl={state.conversation.messages.slice(0, index).reverse().flatMap((m) => m.attachments ?? []).find((a) => a.type === "image" && a.previewUrl)?.previewUrl} />}
            </div>
          </article>
        ))}
      </section>

      <form className="composer" onSubmit={(event) => void submit(event)}>
        {state.draftAttachment && (
          <div className="composer-attachment" aria-live="polite">
            <img src={state.draftAttachment.previewUrl} alt="Screenshot attached to draft" />
            <div><strong>Screenshot attached</strong><small>Moves into your message when sent</small></div>
            <button type="button" className="remove-attachment" aria-label="Remove screenshot" onClick={() => setState(removeDraftAttachment(state))}><X /></button>
          </div>
        )}
        {state.draftFiles.map((attachment) => <div className="composer-attachment" key={attachment.id}>
          {attachment.previewUrl && <img src={attachment.previewUrl} alt={attachment.filename} />}
          <div><strong>{attachment.filename}</strong><small>{((attachment.size ?? 0)/1024).toFixed(1)} KB · Validated on send</small></div>
          <button className="remove-attachment" type="button" aria-label={"Remove " + attachment.filename} onClick={() => setState((current) => ({...current, draftFiles: current.draftFiles.filter((file) => file.id !== attachment.id)}))}><X /></button>
        </div>)}
        <div className="composer-tools">
          <input type="file" ref={filePicker} hidden multiple onChange={(event) => void pickFiles(event.target.files)} />
          <button type="button" className="secondary icon-button" title="Attach files" aria-label="Attach files" disabled={picking || Boolean(processingId) || !settings.attachments_allowed} onClick={() => filePicker.current?.click()}><Paperclip /></button>
          <select aria-label="Expert" title={catalogue.manual_experts_available ? "Select a specific expert" : "Manual routing requires Stage 3 routing integration"} value={state.conversation.expertSelection.expert_id ?? ""} disabled={Boolean(processingId)}
            onChange={(event) => setState((current) => setExpertSelection(current, event.target.value))}>
            <option value="">Auto</option>{catalogue.experts.map((expert) => <option key={expert.id} value={expert.id} disabled={!catalogue.manual_experts_available}>{expert.label}</option>)}
          </select>
          <small>{settings.cloud_allowed ? "Cloud allowed" : "Local only"}{!catalogue.manual_experts_available && " · Manual routing pending"}</small>
        </div>
        <textarea
          ref={input}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              void submit();
            }
          }}
          placeholder={state.draftAttachment ? "Ask anything…" : "Message…"}
          rows={2}
          aria-label="Chat message"
        />
        <button className="send-button" type="submit" disabled={picking || !canSend(state, query, processingId !== null)} aria-label="Send message"><ArrowUp /></button>
      </form>

      {preview && (
        <button className="image-preview" onClick={() => setPreview(null)} aria-label="Close image preview">
          <img src={preview} alt="Captured screenshot preview" />
        </button>
      )}
    </main>
  );
}

function resultCaptureId(capture: { capture_id: string }) {
  return capture.capture_id;
}
