import { useState } from "react";
import { Check, ChevronDown, CircleAlert, LoaderCircle } from "lucide-react";
import { RegionOverlay } from "./RegionOverlay";
import type { AnalyzeResponse, TraceEvent } from "../types/api";

function TraceIcon({ event }: { event: TraceEvent }) {
  if (event.status === "complete") return <Check className="trace-ok" />;
  if (event.status === "failed") return <CircleAlert className="trace-error" />;
  return <LoaderCircle />;
}

function label(stage: string) {
  return stage.replaceAll("_", " ").replace(/^./, (character) => character.toUpperCase());
}

export function TracePanel({ response, imageUrl }: { response: AnalyzeResponse; imageUrl?: string }) {
  const [open, setOpen] = useState(false);
  const leafExpert = response.route.leaf_route
    ?? (response.route.sub_expert ? `${response.mir_summary.primary_modality}/${response.route.sub_expert}` : response.route.expert);
  return (
    <section className="trace-panel">
      <button className="trace-toggle" onClick={() => setOpen((value) => !value)} aria-expanded={open}>
        <span>Show Process</span><ChevronDown className={open ? "rotated" : ""} />
      </button>
      {open && (
        <div className="trace-content">
          {response.trace.map((event, index) => (
            <div className="trace-row" key={`${event.stage}-${index}`}>
              <TraceIcon event={event} />
              <div><strong>{label(event.stage)}</strong>{event.message && <small>{event.message}</small>}</div>
            </div>
          ))}
          <dl className="trace-facts">
            <div><dt>Modality</dt><dd>{response.mir_summary.primary_modality} · {Math.round(response.mir_summary.confidence * 100)}%</dd></div>
            <div><dt>Intent</dt><dd>{response.route.intent}</dd></div>
            <div><dt>Expert</dt><dd>{leafExpert}</dd></div>
            {response.route.routing_confidence != null && (
              <div><dt>Route confidence</dt><dd>{Math.round(response.route.routing_confidence * 100)}%</dd></div>
            )}
            <div><dt>Provider</dt><dd>{response.route.provider ?? "None"}</dd></div>
            <div><dt>Total</dt><dd>{(response.metrics.latency_ms / 1000).toFixed(2)} sec</dd></div>
            <div><dt>Cloud image</dt><dd>{response.metrics.cloud_image_uploaded ? "Uploaded" : "Not uploaded"}</dd></div>
            <div><dt>API calls</dt><dd>{response.metrics.api_calls}</dd></div>
          </dl>
          {response.sources?.length ? <section><strong>Document evidence</strong>{response.sources.map((source) => <small key={source.file_id + ":" + source.ordinal}>{source.name} · chunk {source.ordinal+1}</small>)}</section> : null}
          {response.region_summaries?.length ? <section><strong>Detected regions</strong>
            {response.region_summaries.map((region) => <dl className="trace-facts" key={region.id}>
              <div><dt>Region</dt><dd>{region.id}</dd></div>
              {Object.entries({ Modality: region.modality, Confidence: region.confidence, Bounds: region.bbox ? JSON.stringify(region.bbox) : undefined, VDS: region.vds_score, Representation: region.representation, Expert: region.expert, Route: region.routing_decision, Provider: region.provider, Status: region.execution_status, "Latency (ms)": region.latency_ms, Failure: region.failure }).filter(([,value]) => value != null).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{String(value)}</dd></div>)}
            </dl>)}
            {imageUrl && <RegionOverlay imageUrl={imageUrl} regions={response.region_summaries} />}
            <small>Global route shown above; region execution is reported only when provided.</small>
          </section> : null}
        </div>
      )}
    </section>
  );
}
