import type { RegionSummary } from "./types/api";

export function regionPercent(region: RegionSummary, width: number, height: number) {
  const b = region.bbox;
  if (!b || width <= 0 || height <= 0) return null;
  const x = b.x ?? b.x1;
  const y = b.y ?? b.y1;
  const w = b.width ?? (b.x2 != null && x != null ? b.x2 - x : undefined);
  const h = b.height ?? (b.y2 != null && y != null ? b.y2 - y : undefined);
  if (x == null || y == null || w == null || h == null || ![x,y,w,h].every(Number.isFinite) || w <= 0 || h <= 0) return null;
  const left = Math.max(0, x), top = Math.max(0, y);
  const right = Math.min(width, x+w), bottom = Math.min(height, y+h);
  if (right <= left || bottom <= top) return null;
  return { left: left/width*100, top: top/height*100, width: (right-left)/width*100, height: (bottom-top)/height*100 };
}
