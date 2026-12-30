import { useEffect, useState } from "react";
import { platformRequest } from "../services/backendClient";
import type { FileMetadata, PrivacySettings } from "../types/api";

interface Analytics {
  requests: number; failures: number; api_calls: number; average_latency_ms: number | null;
  tokens: number | null; cost: number | null;
  providers: { provider: string; requests: number; failures: number; average_latency_ms: number | null }[];
  experts: { expert: string; requests: number }[];
  days: { day: string; requests: number; failures: number }[];
  token_reported_attempts?: number; budgets?: {provider:string; your_attempts_today:number; configured_daily_limit:number|null}[];
  budget_note?: string;
}
export function PlatformPanel({ close, settings, setSettings }: {
  close: () => void; settings: PrivacySettings; setSettings: (value: PrivacySettings) => void;
}) {
  const [files, setFiles] = useState<FileMetadata[]>([]);
  const [memories, setMemories] = useState<{id: string; text: string}[]>([]);
  const [memory, setMemory] = useState("");
  const [analytics, setAnalytics] = useState<Analytics | null>(null);
  const [error, setError] = useState("");
  function refresh() {
    void Promise.all([
      platformRequest<FileMetadata[]>("GET", "/api/platform/files"),
      platformRequest<{id: string; text: string}[]>("GET", "/api/platform/memories"),
      platformRequest<Analytics>("GET", "/api/platform/analytics"),
    ]).then(([documents, facts, usage]) => { setFiles(documents); setMemories(facts); setAnalytics(usage); })
      .catch((reason: Error) => setError(reason.message));
  }
  useEffect(refresh, []);
  function action(method: "POST" | "PUT" | "DELETE", path: string, body?: unknown) {
    setError("");
    void platformRequest(method, path, body).then(refresh).catch((reason: Error) => setError(reason.message));
  }
  function toggle(key: keyof PrivacySettings) {
    const next = { ...settings, [key]: !settings[key] };
    void platformRequest<PrivacySettings>("PUT", "/api/platform/settings", next).then(setSettings)
      .catch((reason: Error) => setError(reason.message));
  }
  return <aside className="platform-panel">
    <div className="panel-heading"><strong>Privacy, knowledge & usage</strong><button className="secondary" onClick={close}>Close</button></div>
    {error && <p className="platform-error" role="alert">{error}</p>}
    <h3>Privacy</h3>
    <label className="check-label"><input type="checkbox" checked={settings.cloud_allowed} onChange={() => toggle("cloud_allowed")} /> Allow cloud providers</label>
    <small>{settings.cloud_allowed ? "Cloud processing allowed unless sensitive content requires local processing." : "Local-only processing. A configured local provider may be required."}</small>
    <label className="check-label"><input type="checkbox" checked={settings.attachments_allowed} onChange={() => toggle("attachments_allowed")} /> Process attachments and knowledge files</label>
    <label className="check-label"><input type="checkbox" checked={settings.memory_enabled} onChange={() => toggle("memory_enabled")} /> Retrieve saved memories</label>
    <h3>Saved memory</h3>
    <form onSubmit={(e) => { e.preventDefault(); action("POST", "/api/platform/memories", {text: memory}); setMemory(""); }}>
      <input value={memory} onChange={(e) => setMemory(e.target.value)} placeholder="Add a project fact or preference" maxLength={1000} />
      <button type="submit" className="secondary" disabled={!settings.memory_enabled || !memory.trim()}>Remember</button>
    </form>
    {memories.map((item) => <div className="platform-entry" key={item.id}><span>{item.text}</span><button className="secondary" onClick={() => action("DELETE", "/api/platform/memories/" + item.id)}>Delete</button></div>)}
    <h3>Indexed files</h3>
    {!files.length && <small>No uploaded files.</small>}
    {files.map((file) => <div className="platform-entry" key={file.id}>
      <span>{file.name}<small>{file.status} · {(file.size/1024).toFixed(1)} KB</small></span>
      <button className="secondary" onClick={() => action("POST", "/api/platform/files/" + file.id + "/reindex")}>Reindex</button>
      <button className="secondary" onClick={() => action("DELETE", "/api/platform/files/" + file.id)}>Delete</button>
    </div>)}
    <h3>Usage history</h3>
    {analytics && <div>
      <dl className="trace-facts"><div><dt>Requests</dt><dd>{analytics.requests}</dd></div><div><dt>Failures</dt><dd>{analytics.failures}</dd></div>
        <div><dt>Provider attempts</dt><dd>{analytics.api_calls}</dd></div><div><dt>Average latency</dt><dd>{analytics.average_latency_ms?.toFixed(0) ?? "Unavailable"} ms</dd></div>
        <div><dt>Reported tokens</dt><dd>{analytics.tokens ?? "Unavailable"}{analytics.token_reported_attempts != null ? " · " + analytics.token_reported_attempts + " reporting attempts" : ""}</dd></div><div><dt>Cost</dt><dd>{analytics.cost ?? "Unavailable"}</dd></div></dl>
      {analytics.providers.map((p) => <p key={p.provider}>{p.provider}: {p.requests} attempts · {p.failures} failures · {p.average_latency_ms?.toFixed(0) ?? "—"} ms</p>)}
      {analytics.experts.map((e) => <p key={e.expert}>{e.expert}: {e.requests} requests</p>)}
      {analytics.budgets?.map((budget) => <p key={budget.provider}>{budget.provider}: {budget.your_attempts_today} attempts today · {budget.configured_daily_limit ?? "No configured"} daily limit</p>)}
      <small>{analytics.budget_note}</small>
      {analytics.days.map((day) => <p key={day.day}>{day.day}: {day.requests} requests · {day.failures} failed</p>)}
    </div>}
  </aside>;
}
