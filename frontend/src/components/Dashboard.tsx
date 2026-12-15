import { useEffect, useMemo, useState, type ReactNode } from "react";
import { fmtNumber, useLang } from "../i18n";
import { useCountUp } from "../useCountUp";
import { COLORS } from "../lib";
import type { AnalyzeResult, Spot } from "../types";
import { AlertIcon, DownloadIcon, RefreshIcon, SortIcon, StatusIcon } from "./icons";

interface Props {
  result: AnalyzeResult | null;
  selectedId: number | null;
  onSelect: (id: number | null) => void;
  onDownload: () => void;
  onReset: () => void;
}

export function Dashboard({ result, selectedId, onSelect, onDownload, onReset }: Props) {
  const { t, lang } = useLang();
  const s = result?.summary ?? { total: 0, available: 0, occupied: 0, occupancy_pct: 0 };
  const lowCount = result?.spots.filter((x) => x.low_confidence).length ?? 0;

  return (
    <section id="summary" aria-labelledby="dash-heading" className="rise scroll-mt-20 space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 id="dash-heading" className="text-lg font-medium tracking-[-0.01em]">{t.dashboard}</h2>
          <p className="text-sm text-muted">{t.thisPhotoOnly}</p>
        </div>
        {result && (
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn-primary" onClick={onDownload}>
              <DownloadIcon /> {t.download}
            </button>
            <button type="button" className="btn-secondary" onClick={onReset}>
              <RefreshIcon /> {t.analyzeAnother}
            </button>
          </div>
        )}
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        {/* 2. occupancy gauge */}
        <Card title={t.lotOccupancy}>
          <OccupancyGauge pct={s.occupancy_pct} lang={lang} />
          <p className="mt-1 text-center text-sm text-muted">{result ? t.occupiedOfTotal(s.occupied, s.total) : t.noPhotoYet}</p>
        </Card>

        {/* 3. available vs occupied */}
        <Card title={t.split}>
          <SplitBar available={s.available} occupied={s.occupied} />
          <ul className="mt-4 space-y-2 text-sm">
            <LegendRow color={COLORS.available} label={t.available} value={s.available} />
            <LegendRow color={COLORS.occupied} label={t.occupied} value={s.occupied} dashed />
          </ul>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
        {/* 4. spot table */}
        <Card title={t.spotTable}>
          <SpotTable spots={result?.spots ?? []} selectedId={selectedId} onSelect={onSelect} />
        </Card>

        {/* 5. analysis info */}
        <Card title={t.analysisInfo}>
          {result ? (
            <dl className="divide-y divide-line text-sm">
              <InfoRow k={t.inferenceTime} v={`${fmtNumber(result.inference_ms, lang)} ms`} />
              <InfoRow k={t.imageSize} v={`${result.image.width} × ${result.image.height} px`} />
              <InfoRow k={t.confThreshold} v={fmtNumber(result.conf_threshold, lang, 2)} />
              <InfoRow
                k={t.lowConfSpots}
                v={
                  <span className="flex flex-col items-end">
                    <span className="tabular-nums">{lowCount}</span>
                    <span className="text-xs text-muted">{t.lowConfBelow(result.low_conf_threshold)}</span>
                  </span>
                }
              />
              <InfoRow k={t.nms} v={result.nms_free ? t.nmsFree : t.nmsOn} />
              <InfoRow k={t.model} v={<span className="break-all">{result.model}</span>} />
            </dl>
          ) : (
            <p className="text-sm text-muted">{t.noPhotoYet}</p>
          )}
        </Card>
      </div>
    </section>
  );
}

function Card({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="card p-5 sm:p-6">
      <h3 className="mb-5 flex items-center gap-3 text-[13px] font-medium text-body">
        {title}
        <span className="h-px flex-1 bg-line" aria-hidden />
      </h3>
      {children}
    </div>
  );
}

export function SummaryTiles({ result }: { result: AnalyzeResult }) {
  const { t } = useLang();
  const s = result.summary;
  return (
    <div className="grid grid-cols-3 gap-3 sm:gap-4">
      <StatTile label={t.totalSpots} value={s.total} />
      <StatTile label={t.available} value={s.available} swatch={COLORS.available} />
      <StatTile label={t.occupied} value={s.occupied} swatch={COLORS.occupied} dashed />
    </div>
  );
}

function StatTile({ label, value, swatch, dashed }: { label: string; value: number; swatch?: string; dashed?: boolean }) {
  const shown = Math.round(useCountUp(value, 900));
  return (
    <div className="glass relative overflow-hidden p-4 sm:p-5">
      {swatch && (
        <span
          aria-hidden
          className="absolute inset-x-5 top-0 h-[3px] rounded-b-full"
          style={{ background: dashed ? `repeating-linear-gradient(90deg, ${swatch} 0 8px, transparent 8px 12px)` : swatch }}
        />
      )}
      <p className="text-xs text-body sm:text-[13px]">
        <span className="truncate">{label}</span>
      </p>
      <p className="mt-3 font-mono text-4xl font-medium tabular-nums leading-none tracking-[-0.03em] sm:text-5xl">{shown}</p>
    </div>
  );
}

/** Instrument-style semicircle meter: tick marks, an arc that sweeps in, and a counting figure. */
function OccupancyGauge({ pct, lang }: { pct: number; lang: "en" | "id" }) {
  const r = 80;
  const arc = `M ${100 - r} 100 A ${r} ${r} 0 0 1 ${100 + r} 100`;
  const v = Math.max(0, Math.min(100, pct));
  const [on, setOn] = useState(false);
  useEffect(() => {
    const id = requestAnimationFrame(() => setOn(true));
    return () => cancelAnimationFrame(id);
  }, []);
  const shown = useCountUp(v, 1100);
  const ticks = Array.from({ length: 21 }, (_, i) => i * 5);
  return (
    <div className="relative mx-auto w-full max-w-[300px]">
      <svg viewBox="-8 -10 216 126" className="w-full" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={v} aria-label={`${fmtNumber(v, lang, 1)}%`}>
        {ticks.map((p) => {
          const a = Math.PI * (1 - p / 100);
          const major = p % 25 === 0;
          const r1 = r + 14;
          const r2 = r + (major ? 22 : 18);
          return (
            <line
              key={p}
              x1={100 + r1 * Math.cos(a)}
              y1={100 - r1 * Math.sin(a)}
              x2={100 + r2 * Math.cos(a)}
              y2={100 - r2 * Math.sin(a)}
              stroke="#14231b"
              strokeOpacity={major ? 0.4 : 0.16}
              strokeWidth={major ? 1.4 : 1}
              strokeLinecap="round"
            />
          );
        })}
        <path d={arc} fill="none" stroke="#14231b" strokeOpacity={0.08} strokeWidth={14} strokeLinecap="round" />
        {v > 0 && (
          <path
            d={arc}
            fill="none"
            stroke={COLORS.occupied}
            strokeWidth={14}
            strokeLinecap="round"
            pathLength={100}
            strokeDasharray={`${on ? v : 0} 100`}
            style={{ transition: "stroke-dasharray 1.1s cubic-bezier(0.22, 1, 0.36, 1)" }}
          />
        )}
      </svg>
      <p className="absolute inset-x-0 bottom-0 text-center font-mono text-6xl font-medium leading-none tabular-nums tracking-[-0.04em]">
        {fmtNumber(shown, lang, 0)}
        <span className="text-2xl text-muted">%</span>
      </p>
    </div>
  );
}

/** Tall segmented bar (28px): one whole split into two parts, 2px surface gap, share printed inside. */
function SplitBar({ available, occupied }: { available: number; occupied: number }) {
  const { t } = useLang();
  const total = available + occupied;
  if (!total) return <div className="h-7 rounded bg-raised" aria-hidden />;
  const parts = [
    { key: "a", n: available, color: COLORS.available, ink: "#ffffff", name: t.available },
    { key: "o", n: occupied, color: COLORS.occupied, ink: "#0b0b0b", name: t.occupied },
  ].filter((p) => p.n > 0);
  return (
    <div className="grow-x flex h-7 gap-[2px]" role="img" aria-label={parts.map((p) => `${p.name} ${p.n} (${Math.round((100 * p.n) / total)}%)`).join(", ")}>
      {parts.map((p) => {
        const share = (100 * p.n) / total;
        return (
          <div
            key={p.key}
            title={`${p.name}: ${p.n} (${Math.round(share)}%)`}
            className="flex items-center rounded px-2 font-mono text-xs font-medium"
            style={{ width: `${share}%`, background: p.color, color: p.ink }}
          >
            {share >= 12 ? `${Math.round(share)}%` : ""}
          </div>
        );
      })}
    </div>
  );
}

function LegendRow({ color, label, value, dashed }: { color: string; label: string; value: number; dashed?: boolean }) {
  return (
    <li className="flex items-center justify-between">
      <span className="flex items-center gap-2">
        <span aria-hidden className="size-3 rounded-[3px]" style={{ background: color, outline: dashed ? `1px dashed ${color}` : undefined, outlineOffset: 1 }} />
        {label}
      </span>
      <span className="font-mono tabular-nums">{value}</span>
    </li>
  );
}

function InfoRow({ k, v }: { k: string; v: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 py-2.5 first:pt-0 last:pb-0">
      <dt className="text-body">{k}</dt>
      <dd className="text-right font-mono text-[13px]">{v}</dd>
    </div>
  );
}

type SortKey = "id" | "status" | "confidence";

function SpotTable({ spots, selectedId, onSelect }: { spots: Spot[]; selectedId: number | null; onSelect: (id: number | null) => void }) {
  const { t, lang } = useLang();
  const [sort, setSort] = useState<{ key: SortKey; dir: "asc" | "desc" }>({ key: "id", dir: "asc" });

  const rows = useMemo(() => {
    const m = sort.dir === "asc" ? 1 : -1;
    return [...spots].sort((a, b) => {
      const d =
        sort.key === "id" ? a.id - b.id : sort.key === "confidence" ? a.confidence - b.confidence : a.status.localeCompare(b.status);
      return d !== 0 ? d * m : a.id - b.id;
    });
  }, [spots, sort]);

  const toggle = (key: SortKey) =>
    setSort((s) => (s.key === key ? { key, dir: s.dir === "asc" ? "desc" : "asc" } : { key, dir: "asc" }));

  const header = (key: SortKey, label: string, align = "text-left") => {
    const active = sort.key === key;
    return (
      <th scope="col" aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"} className={`sticky top-0 z-10 bg-[rgb(250_249_243/0.92)] px-3 py-2.5 text-xs font-normal backdrop-blur ${align}`}>
        <button type="button" onClick={() => toggle(key)} className="inline-flex items-center gap-1 text-muted hover:text-ink" aria-label={t.sortBy(label)}>
          {label}
          <SortIcon dir={active ? sort.dir : null} />
        </button>
      </th>
    );
  };

  if (!spots.length) return <p className="text-sm text-muted">{t.noPhotoYet}</p>;

  return (
    <div className="scroll-soft max-h-[380px] overflow-auto rounded-xl border border-line bg-white/50">
      <table className="w-full text-sm">
        <thead className="border-b border-line">
          <tr>
            {header("id", t.colSpot)}
            {header("status", t.colStatus)}
            {header("confidence", t.colConfidence, "text-right")}
          </tr>
        </thead>
        <tbody>
          {rows.map((s) => {
            const sel = s.id === selectedId;
            const avail = s.status === "available";
            return (
              <tr
                key={s.id}
                onClick={() => onSelect(sel ? null : s.id)}
                className={`cursor-pointer border-b border-line last:border-0 ${sel ? "bg-raised" : "hover:bg-raised/60"}`}
              >
                <td className="px-3 py-2">
                  <button type="button" aria-pressed={sel} onClick={(e) => { e.stopPropagation(); onSelect(sel ? null : s.id); }} className="font-mono font-medium tabular-nums underline-offset-2 hover:underline">
                    {s.id}
                  </button>
                </td>
                <td className="px-3 py-2">
                  <span className={`inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-xs ${avail ? "bg-avail-soft text-avail-ink" : "bg-occ-soft text-occ-ink"}`}>
                    <StatusIcon status={s.status} width={13} height={13} />
                    {avail ? t.available : t.occupied}
                  </span>
                </td>
                <td className="px-3 py-2 text-right">
                  <span className="inline-flex items-center justify-end gap-2">
                    {s.low_confidence && (
                      <span title={t.lowConfidence} className="inline-flex items-center gap-1 whitespace-nowrap rounded-md bg-raised px-1.5 py-0.5 text-xs text-body">
                        <AlertIcon width={12} height={12} />
                        <span className="sr-only sm:not-sr-only">{t.lowConfidence}</span>
                      </span>
                    )}
                    <span className="font-mono text-[13px] tabular-nums">{fmtNumber(s.confidence * 100, lang, 0)}%</span>
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
