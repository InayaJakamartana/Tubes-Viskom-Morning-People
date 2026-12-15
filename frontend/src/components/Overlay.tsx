import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { useLang } from "../i18n";
import { COLORS, centroid, labelSize } from "../lib";
import type { AnalyzeResult, Filter, Spot } from "../types";

type Poly = [number, number][];

interface Props {
  result: AnalyzeResult;
  filter: Filter;
  selectedId: number | null;
  /** stall hovered in the list: shown as a light preview while nothing is locked in, or instead of the locked one */
  previewId: number | null;
  onSelect: (id: number | null) => void;
}

const GLIDE_MS = 320;
const DIM_LOCKED = 0.55;
const DIM_PREVIEW = 0.32;

/**
 * SVG layer over the photo. The viewBox is the original image size, so the backend's
 * pixel coordinates are used as-is and the layer scales with the image (resize-safe).
 *
 * Focus (a selected or previewed stall): the photo around the stall is darkened and the stall keeps the
 * photo's own brightness. Moving the focus to another stall glides the lit area and the label across.
 */
export function Overlay({ result, filter, selectedId, previewId, onSelect }: Props) {
  const { t } = useLang();
  const { width: W, height: H } = result.image;
  const maskId = `spot-hole-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;

  const focusId = previewId ?? selectedId;
  const focus = result.spots.find((s) => s.id === focusId) ?? null;
  const locked = selectedId !== null; // a click locked a stall in: other boxes are hidden
  const poly = useGlide(focus?.polygon ?? null);
  const shown = focus ? poly : null; // null while fading out
  const holePts = (poly ?? []).map((p) => p.join(",")).join(" ");

  // all other boxes: hidden while a stall is locked in, under the light dim while previewing
  const others = locked ? [] : result.spots.filter((s) => s.id !== focusId);

  return (
    <>
      <svg
        className="absolute inset-0 h-full w-full"
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        onClick={(e) => e.target === e.currentTarget && onSelect(null)}
      >
        {others.map((s) => (
          <SpotShape key={s.id} s={s} W={W} filter={filter} onClick={() => onSelect(s.id)} />
        ))}

        {poly && (
          <g pointerEvents="none" style={{ opacity: focus ? 1 : 0, transition: "opacity 200ms var(--ease-out)" }}>
            <defs>
              <mask id={maskId}>
                <rect width={W} height={H} fill="white" />
                <polygon points={holePts} fill="black" />
              </mask>
            </defs>
            <rect
              width={W}
              height={H}
              fill="#0b1510"
              mask={`url(#${maskId})`}
              className="spot-dim"
              style={{ fillOpacity: locked ? DIM_LOCKED : DIM_PREVIEW, transition: "fill-opacity 200ms var(--ease-out)" }}
            />
          </g>
        )}

        {focus && shown && (
          <g
            className="cursor-pointer"
            onClick={() => onSelect(focus.id === selectedId ? null : focus.id)}
            role="img"
            aria-label={`${t.spot} ${focus.id}: ${focus.status === "available" ? t.available : t.occupied}`}
          >
            <polygon
              points={shown.map((p) => p.join(",")).join(" ")}
              fill="transparent"
              stroke={focus.status === "available" ? COLORS.available : COLORS.occupied}
              strokeWidth={2}
              strokeDasharray={focus.status === "occupied" ? "6 4" : undefined}
              vectorEffect="non-scaling-stroke"
              strokeLinejoin="round"
            />
          </g>
        )}
      </svg>

      {focus && shown && <SpotLabel spot={focus} poly={shown} W={W} H={H} />}
    </>
  );
}

/** A stall in the normal view: tinted box with its number badge. */
function SpotShape({ s, W, filter, onClick }: { s: Spot; W: number; filter: Filter; onClick: () => void }) {
  const { t } = useLang();
  const color = s.status === "available" ? COLORS.available : COLORS.occupied;
  const inFilter = filter === "all" || s.status === filter;
  const pts = s.polygon.map((p) => p.join(",")).join(" ");
  const [cx, cy] = centroid(s.polygon);
  const fs = labelSize(s, W);
  const statusText = s.status === "available" ? t.available : t.occupied;
  return (
    <g
      opacity={inFilter ? 1 : 0.18}
      className="cursor-pointer transition-opacity duration-150"
      onClick={onClick}
      role="img"
      aria-label={`${t.spot} ${s.id}: ${statusText}`}
    >
      <title>{`${t.spot} ${s.id} · ${statusText} · ${Math.round(s.confidence * 100)}%${s.low_confidence ? ` · ${t.lowConfidence}` : ""}`}</title>
      <polygon
        points={pts}
        fill={color}
        fillOpacity={0.16}
        stroke={color}
        strokeWidth={2}
        strokeDasharray={s.status === "occupied" ? "6 4" : undefined}
        vectorEffect="non-scaling-stroke"
        strokeLinejoin="round"
      />
      <circle cx={cx} cy={cy} r={fs * 0.85} fill="#ffffff" stroke={color} strokeWidth={Math.max(1.5, fs / 7)} />
      <text
        x={cx}
        y={cy}
        dy="0.35em"
        textAnchor="middle"
        fontSize={fs}
        fontWeight={500}
        fill={COLORS.ink}
        style={{ fontFamily: "'Geist Mono Variable', ui-monospace, monospace", fontVariantNumeric: "tabular-nums", pointerEvents: "none" }}
      >
        {s.id}
      </text>
      {s.low_confidence && (
        <text
          x={cx + fs * 0.75}
          y={cy - fs * 0.6}
          fontSize={fs * 0.8}
          fontWeight={700}
          fill={COLORS.ink}
          stroke="#fff"
          strokeWidth={fs * 0.15}
          paintOrder="stroke"
          style={{ pointerEvents: "none" }}
        >
          ?
        </text>
      )}
    </g>
  );
}

/**
 * Glass label next to the focused stall: number, status, confidence. Sits above the stall (below it when
 * there is no room), joined to it by a short line, and is kept inside the photo horizontally.
 */
function SpotLabel({ spot, poly, W, H }: { spot: Spot; poly: Poly; W: number; H: number }) {
  const { t } = useLang();
  const ref = useRef<HTMLDivElement>(null);
  const [shift, setShift] = useState(0);
  const [below, setBelow] = useState(false);

  const xs = poly.map((p) => p[0]);
  const ys = poly.map((p) => p[1]);
  const cx = ((Math.min(...xs) + Math.max(...xs)) / 2 / W) * 100;
  const top = (Math.min(...ys) / H) * 100;
  const bottom = (Math.max(...ys) / H) * 100;
  const avail = spot.status === "available";

  // keep the label inside the photo: measure it against its container and shift sideways if needed
  useLayoutEffect(() => {
    const el = ref.current;
    const box = el?.parentElement?.getBoundingClientRect();
    if (!el || !box) return;
    const w = el.offsetWidth;
    setBelow((top / 100) * box.height < el.offsetHeight + 16); // not enough room above the stall
    const centre = (cx / 100) * box.width;
    const pad = 8;
    const left = centre - w / 2;
    const right = centre + w / 2;
    setShift(left < pad ? pad - left : right > box.width - pad ? box.width - pad - right : 0);
  }, [cx, top, spot.id, t]);

  return (
    <div
      className="pointer-events-none absolute z-10 flex flex-col items-center"
      style={{
        left: `${cx}%`,
        top: below ? `${bottom}%` : `${top}%`,
        transform: `translate(calc(-50% + ${shift}px), ${below ? "0" : "-100%"})`,
        flexDirection: below ? "column-reverse" : "column",
      }}
    >
      <div
        ref={ref}
        role="status"
        aria-live="polite"
        className="spot-label whitespace-nowrap rounded-[10px] border border-white/60 bg-white/80 px-3 py-2 text-ink shadow-[0_8px_24px_rgb(11_21_16/0.28)] backdrop-blur-md"
      >
        <div className="flex items-center gap-2 text-[13px] font-medium">
          <span className="font-mono tabular-nums">
            {t.colSpot} {spot.id}
          </span>
          <span aria-hidden className="h-3 w-px bg-ink/15" />
          <span className="flex items-center gap-1.5" style={{ color: avail ? "#166534" : "#92400e" }}>
            <span aria-hidden className="size-2 rounded-full" style={{ background: avail ? COLORS.available : COLORS.occupied }} />
            {avail ? t.available : t.occupied}
          </span>
        </div>
        <div className="mt-0.5 font-mono text-[11px] tabular-nums text-body">
          {t.confidenceShort(Math.round(spot.confidence * 100))}
          {spot.low_confidence && <span className="text-occ-ink"> · {t.lowConfidence}</span>}
        </div>
      </div>
      {/* leader line from the label to the stall edge, in the label's own column */}
      <span aria-hidden className="h-2.5 w-px bg-white/90" style={{ transform: `translateX(${-shift}px)` }} />
    </div>
  );
}

/** Animates a polygon to each new target (corner by corner). Keeps the last shape when the target goes away. */
function useGlide(target: Poly | null): Poly | null {
  const [poly, setPoly] = useState<Poly | null>(target);
  const cur = useRef<Poly | null>(target);

  useEffect(() => {
    if (!target) {
      cur.current = null; // the next focus appears in place instead of gliding from a stale position
      return;
    }
    const from = cur.current;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!from || reduce || from.length !== target.length) {
      cur.current = target;
      setPoly(target);
      return;
    }
    const start = performance.now();
    let raf = 0;
    const step = (now: number) => {
      const k = Math.min(1, (now - start) / GLIDE_MS);
      const e = 1 - Math.pow(1 - k, 3); // ease-out cubic
      const p = from.map(([x, y], i) => [x + (target[i][0] - x) * e, y + (target[i][1] - y) * e]) as Poly;
      cur.current = p;
      setPoly(p);
      if (k < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [target]);

  // a fresh focus (nothing shown before) appears in place on the very first frame
  return cur.current === null && target ? target : poly;
}
