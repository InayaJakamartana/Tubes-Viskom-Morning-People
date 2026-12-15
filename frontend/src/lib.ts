import type { AnalyzeResult, Spot } from "./types";

export const COLORS = {
  available: "#16a34a",
  availableSoft: "#dcfce7",
  occupied: "#d97706",
  occupiedSoft: "#fef3c7",
  ink: "#14231b",
} as const;

export function centroid(poly: [number, number][]): [number, number] {
  const n = poly.length;
  return [poly.reduce((s, p) => s + p[0], 0) / n, poly.reduce((s, p) => s + p[1], 0) / n];
}

/** Length of the shorter side of a 4-corner box. */
export function minEdge(poly: [number, number][]): number {
  const d = (a: [number, number], b: [number, number]) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  return Math.min(d(poly[0], poly[1]), d(poly[1], poly[2]));
}

/** Font size for the spot number, in image pixels. */
export function labelSize(spot: Spot, imageWidth: number): number {
  const s = minEdge(spot.polygon) * 0.42;
  return Math.max(imageWidth * 0.009, Math.min(s, imageWidth * 0.022));
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}

/** Render the photo with all stalls drawn on it and trigger a PNG/JPEG download. */
export async function downloadAnnotated(
  imageUrl: string,
  result: AnalyzeResult,
  labels: { available: string; occupied: string; total: string },
): Promise<void> {
  const img = await loadImage(imageUrl);
  const { width: W, height: H } = result.image;
  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d")!;
  ctx.drawImage(img, 0, 0, W, H);
  const lw = Math.max(2, W / 500);

  for (const s of result.spots) {
    const color = s.status === "available" ? COLORS.available : COLORS.occupied;
    ctx.beginPath();
    s.polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fillStyle = color + "33";
    ctx.fill();
    ctx.setLineDash(s.status === "occupied" ? [lw * 3, lw * 2] : []);
    ctx.lineWidth = lw;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const s of result.spots) {
    const [cx, cy] = centroid(s.polygon);
    const fs = labelSize(s, W);
    const r = fs * 0.85;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.lineWidth = Math.max(1.5, fs / 8);
    ctx.strokeStyle = s.status === "available" ? COLORS.available : COLORS.occupied;
    ctx.stroke();
    ctx.fillStyle = COLORS.ink;
    ctx.font = `500 ${fs}px 'Geist Mono Variable', ui-monospace, monospace`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(s.id), cx, cy + fs * 0.04);
  }

  // footer strip with the counts
  const pad = Math.round(W / 80);
  const fs = Math.round(W / 60);
  ctx.font = `500 ${fs}px 'Geist Mono Variable', ui-monospace, monospace`;
  const text = `${labels.available} ${result.summary.available} · ${labels.occupied} ${result.summary.occupied} · ${labels.total} ${result.summary.total}`;
  const tw = ctx.measureText(text).width;
  ctx.fillStyle = "rgba(255,255,255,0.92)";
  ctx.fillRect(pad, H - pad - fs * 1.8, tw + fs, fs * 1.8);
  ctx.fillStyle = COLORS.ink;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(text, pad + fs / 2, H - pad - fs * 0.9);

  const blob = await new Promise<Blob | null>((res) => canvas.toBlob(res, "image/jpeg", 0.92));
  if (!blob) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `parking-analysis-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.jpg`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
