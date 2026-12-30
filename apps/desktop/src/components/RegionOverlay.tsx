import { useState } from "react";
import type { RegionSummary } from "../types/api";

import { regionPercent } from "../regionGeometry";

export function RegionOverlay({ imageUrl, regions }: { imageUrl: string; regions: RegionSummary[] }) {
  const [show, setShow] = useState(false);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [highlight, setHighlight] = useState("");
  return <section className="region-overlay">
    <label className="check-label"><input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} /> Show region boundaries</label>
    {show && <>
      <div className="region-image"><img src={imageUrl} alt="Original captured content" onLoad={(e) => setSize({width:e.currentTarget.naturalWidth,height:e.currentTarget.naturalHeight})} />
        {regions.map((r) => {
          const box = regionPercent(r, r.image_width ?? size.width, r.image_height ?? size.height);
          if (!box) return null;
          return <button type="button" title={r.id + ": " + (r.modality ?? "region")} key={r.id} className={"region-box" + (r.selected ? " selected" : "") + (highlight === r.id ? " highlighted" : "")} style={{left:box.left+"%",top:box.top+"%",width:box.width+"%",height:box.height+"%"}} onClick={() => setHighlight(r.id)}><span>{r.modality ?? r.id}{r.confidence != null ? " "+Math.round(r.confidence*100)+"%" : ""}</span></button>;
        })}
      </div>
      <select aria-label="Highlight region" value={highlight} onChange={(e) => setHighlight(e.target.value)}><option value="">Highlight a region</option>{regions.map((r) => <option key={r.id} value={r.id}>{r.id}</option>)}</select>
      <small>Dashed: detected · solid: selected for processing (when provided)</small>
    </>}
  </section>;
}
