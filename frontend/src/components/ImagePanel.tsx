import { useEffect, useRef, useState, type DragEvent } from "react";
import { ACCEPTED_TYPES } from "../api";
import { useLang } from "../i18n";
import { COLORS, centroid } from "../lib";
import type { Sample } from "../samples";
import type { AnalyzeResult, AppError, Filter } from "../types";
import { AlertIcon, InfoIcon, RefreshIcon, UploadIcon } from "./icons";
import { Overlay } from "./Overlay";

export type Phase = "idle" | "analyzing" | "result" | "error";

interface Props {
  phase: Phase;
  imageUrl: string | null;
  result: AnalyzeResult | null;
  error: AppError | null;
  filter: Filter;
  selectedId: number | null;
  previewId: number | null;
  onSelect: (id: number | null) => void;
  onFile: (file: File) => void;
  onRetry: (() => void) | null;
  onReset: () => void;
  sample: Sample | null;
  sampleBusy: boolean;
  onSample: () => void;
}

export function ImagePanel(p: Props) {
  const { t } = useLang();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const busy = p.phase === "analyzing";
  const frameRef = useRef<HTMLDivElement>(null);

  // a stall picked from the list may be off-screen (list below the photo on phones, tall photos):
  // scroll so the stall sits mid-screen. A stall clicked on the photo is already visible, so nothing moves.
  useEffect(() => {
    const spot = p.result?.spots.find((s) => s.id === p.selectedId);
    const box = frameRef.current?.getBoundingClientRect();
    if (!spot || !box || !p.result) return;
    const y = box.top + (centroid(spot.polygon)[1] / p.result.image.height) * box.height;
    if (y > 72 && y < window.innerHeight - 48) return;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    window.scrollBy({ top: y - window.innerHeight / 2, behavior: reduce ? "auto" : "smooth" });
  }, [p.selectedId, p.result]);

  const view = p.result?.view_check;
  const sampleButton = (label: string, className: string) => (
    <button type="button" className={className} onClick={p.onSample} disabled={p.sampleBusy || busy}>
      <SampleIcon /> {p.sampleBusy ? t.sampleLoading : label}
    </button>
  );

  const pick = () => inputRef.current?.click();
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files?.[0];
    if (f && !busy) p.onFile(f);
  };

  const fileInput = (
    <input
      ref={inputRef}
      type="file"
      accept={ACCEPTED_TYPES.join(",")}
      className="sr-only"
      tabIndex={-1}
      aria-hidden
      onChange={(e) => {
        const f = e.target.files?.[0];
        e.target.value = "";
        if (f) p.onFile(f);
      }}
    />
  );

  return (
    <section className={`${p.phase === "idle" ? "glass-lens" : "card"} overflow-hidden`} aria-labelledby="photo-heading" aria-busy={busy}>
      <h2 id="photo-heading" className="sr-only">{t.photo}</h2>
      {fileInput}

      {p.phase === "idle" && (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          className={`m-3 flex min-h-[360px] flex-col items-center justify-center gap-6 rounded-xl border border-dashed px-6 py-12 text-center transition-colors duration-150 sm:min-h-[460px] ${
            dragging ? "border-ink bg-white/60" : "border-neutral-400/50 bg-transparent"
          }`}
        >
          <EmptyIllustration />
          <div className="max-w-sm space-y-2">
            <p className="text-xl font-medium tracking-[-0.01em]">{t.emptyTitle}</p>
            <p className="text-sm leading-relaxed text-body">{t.emptyBody}</p>
          </div>
          <div className="flex w-full max-w-[240px] flex-col items-center gap-3">
            <button type="button" className="btn-primary w-full" onClick={pick}>
              <UploadIcon /> {t.upload}
            </button>
            {sampleButton(t.trySample, "btn-secondary w-full")}
            <p className="text-xs text-muted">{t.dropHint}</p>
          </div>
          <div className="space-y-1 text-xs text-muted">
            <p>{t.emptyTip}</p>
            <p className="font-mono">{t.fileSpec}</p>
          </div>
        </div>
      )}

      {p.phase === "error" && p.error && (
        <div role="alert" className="m-3 flex min-h-[360px] flex-col items-center justify-center gap-4 rounded-xl bg-page/60 px-6 py-12 text-center">
          <span className="grid size-12 place-items-center rounded-full bg-red-50 text-red-700">
            <AlertIcon width={22} height={22} />
          </span>
          <div className="max-w-md space-y-1.5">
            <p className="text-lg font-medium">{t.errorTitle}</p>
            <p className="text-sm leading-relaxed text-body">{t.errors[p.error.code]}</p>
            {p.error.code === "model_unavailable" && p.error.detail && (
              <p className="break-words text-xs text-muted">{p.error.detail}</p>
            )}
          </div>
          <div className="flex flex-wrap items-center justify-center gap-3">
            {p.onRetry && (
              <button type="button" className="btn-primary" onClick={p.onRetry}>
                <RefreshIcon /> {t.retry}
              </button>
            )}
            <button type="button" className="btn-secondary" onClick={pick}>
              <UploadIcon /> {t.chooseAnother}
            </button>
          </div>
        </div>
      )}

      {(p.phase === "analyzing" || p.phase === "result") && p.imageUrl && (
        <div className="p-3">
          {p.result?.demo && (
            <p className="mb-3 flex items-start gap-2 rounded-lg bg-ink px-3 py-2 text-xs text-white">
              <InfoIcon width={16} height={16} className="mt-px shrink-0" /> {t.demoBanner}
            </p>
          )}
          {p.phase === "result" && view && !view.likely_cctv && (
            <div role="status" className="mb-3 flex items-start gap-3 rounded-lg border border-occ/40 bg-occ-soft px-4 py-3 text-occ-ink">
              <AlertIcon width={18} height={18} className="mt-0.5 shrink-0" />
              <div className="space-y-1.5">
                <p className="text-sm font-medium">{t.viewWarnTitle}</p>
                <p className="text-xs leading-relaxed">{t.viewWarnBody}</p>
                {view.reasons.length > 0 && (
                  <ul className="list-disc space-y-0.5 pl-4 text-xs leading-relaxed">
                    {view.reasons.map((r) => <li key={r}>{t.viewReasons[r]}</li>)}
                  </ul>
                )}
              </div>
            </div>
          )}
          <div ref={frameRef} className="relative overflow-hidden rounded-xl bg-raised">
            <img
              src={p.imageUrl}
              alt={t.resultAlt}
              className={`block h-auto w-full select-none transition-opacity duration-300 ${busy ? "opacity-70" : ""}`}
              draggable={false}
            />
            {p.phase === "result" && p.result && (
              <Overlay result={p.result} filter={p.filter} selectedId={p.selectedId} previewId={p.previewId} onSelect={p.onSelect} />
            )}
            {busy && (
              <div className="absolute inset-0 overflow-hidden" role="status" aria-live="polite">
                <div className="absolute inset-x-0 top-0 h-0.5 overflow-hidden bg-white/40">
                  <div className="sweep h-full w-1/3 bg-ink" />
                </div>
                <div className="absolute inset-x-0 bottom-0 flex items-center gap-3 bg-card/90 px-4 py-3 backdrop-blur-sm">
                  <p className="text-sm font-medium">{t.analyzing}</p>
                  <p className="text-xs text-muted">{t.analyzingBody}</p>
                </div>
              </div>
            )}
          </div>

          {p.sample && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-2 rounded-lg bg-raised/70 px-3 py-2">
              <p className="min-w-0 text-xs text-body">
                <span className="font-medium text-ink">{t.sampleLabel}</span>
                {" · "}{p.sample.camera}{" · "}{t.weather[p.sample.weather] ?? p.sample.weather}{" · "}
                <span className="whitespace-nowrap font-mono">{p.sample.heldOut ? t.samplesHeldOut : t.samplesSeen}</span>
                <span className="mt-0.5 block text-[11px] text-muted">{t.samplesCredit}</span>
              </p>
              {sampleButton(t.anotherSample, "btn-secondary !h-8 shrink-0 !px-3 text-xs")}
            </div>
          )}
          {p.phase === "result" && p.result && (
            <div className="mt-3">
              <ul className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-body" aria-label={t.legend}>
                <li className="flex items-center gap-1.5">
                  <svg width="22" height="12" aria-hidden><rect x="1" y="1" width="20" height="10" rx="2" fill={COLORS.availableSoft} stroke={COLORS.available} strokeWidth="2" /></svg>
                  {t.legendAvailable}
                </li>
                <li className="flex items-center gap-1.5">
                  <svg width="22" height="12" aria-hidden><rect x="1" y="1" width="20" height="10" rx="2" fill={COLORS.occupiedSoft} stroke={COLORS.occupied} strokeWidth="2" strokeDasharray="4 2.5" /></svg>
                  {t.legendOccupied}
                </li>
                <li className="flex items-center gap-1.5">
                  <span className="font-mono font-medium text-ink">?</span> {t.lowConfidence}
                </li>
              </ul>
            </div>
          )}
          {p.phase === "result" && (
            <p id="limits" className="mt-3 flex scroll-mt-20 items-start gap-2 rounded-lg bg-raised/70 px-3 py-2 text-xs leading-relaxed text-body">
              <InfoIcon width={16} height={16} className="mt-px shrink-0" />
              {t.limitationNote}
            </p>
          )}
        </div>
      )}
    </section>
  );
}

function EmptyIllustration() {
  return (
    <svg width="144" height="88" viewBox="0 0 144 88" aria-hidden>
      {[0, 1, 2, 3, 4].map((i) => (
        <path key={i} d={`M${12 + i * 30} 78 L${24 + i * 30} 10`} stroke="#c9c9c2" strokeWidth="1.5" strokeLinecap="round" />
      ))}
      <path d="M42 78 L51 28 L68 28 L60 78 Z" fill={COLORS.availableSoft} stroke={COLORS.available} strokeWidth="1.5" strokeLinejoin="round" />
      <path d="M72 78 L81 28 L98 28 L90 78 Z" fill={COLORS.occupiedSoft} stroke={COLORS.occupied} strokeWidth="1.5" strokeLinejoin="round" strokeDasharray="4 3" />
    </svg>
  );
}

function SampleIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <rect x="3" y="5" width="18" height="14" rx="2" />
      <circle cx="9" cy="10" r="1.5" />
      <path d="m21 15-4.5-4.5L8 19" />
    </svg>
  );
}
