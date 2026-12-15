import { useEffect, useRef } from "react";
import { useLang } from "../i18n";
import { COLORS } from "../lib";
import type { AnalyzeResult, Filter, Status } from "../types";

interface Props {
  result: AnalyzeResult | null;
  filter: Filter;
  selectedId: number | null;
  onSelect: (id: number | null) => void;
  /** hovering a number previews its stall on the photo (mouse only) */
  onPreview: (id: number | null) => void;
}

export function SuggestedSpots({ result, filter, selectedId, onSelect, onPreview }: Props) {
  const { t } = useLang();
  const listRef = useRef<HTMLDivElement>(null);
  const leaveTimer = useRef<number | undefined>(undefined);
  const previewOn = (id: number) => {
    window.clearTimeout(leaveTimer.current);
    onPreview(id);
  };
  // wait a moment before clearing, so sliding from one number to the next glides instead of flickering
  const previewOff = () => {
    window.clearTimeout(leaveTimer.current);
    leaveTimer.current = window.setTimeout(() => onPreview(null), 90);
  };
  useEffect(() => () => window.clearTimeout(leaveTimer.current), []);

  // when a stall is clicked on the photo, bring its number into view
  useEffect(() => {
    if (selectedId == null) return;
    listRef.current?.querySelector<HTMLElement>(`[data-spot="${selectedId}"]`)?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [selectedId]);

  const groups: { status: Status; title: string; ids: number[] }[] = [];
  if (filter !== "occupied") groups.push({ status: "available", title: t.availableSpots, ids: result?.available_ids ?? [] });
  if (filter !== "available") groups.push({ status: "occupied", title: t.occupiedSpots, ids: result?.occupied_ids ?? [] });
  const lowConf = new Set(result?.spots.filter((s) => s.low_confidence).map((s) => s.id));

  return (
    <section id="spot-panel" role="tabpanel" aria-labelledby={`tab-${filter}`} className="card rise p-5 sm:p-6">
      <div className="flex items-baseline justify-between">
        <h2 className="text-base font-medium tracking-[-0.01em]">{t.suggested}</h2>
        {result && <span className="font-mono text-xs tabular-nums text-muted">{result.summary.total}</span>}
      </div>
      {!result ? (
        <p className="mt-3 text-sm text-muted">{t.noPhotoYet}</p>
      ) : (
        <>
          <p className="mt-1 text-xs text-muted">{t.selectSpotHint}</p>
          <ShareBar available={result.summary.available} occupied={result.summary.occupied} />
          <div
            ref={listRef}
            className="scroll-soft -mr-2 mt-4 max-h-[440px] space-y-6 overflow-y-auto pb-6 pr-2 pt-1.5 [mask-image:linear-gradient(to_bottom,#000_calc(100%-28px),transparent)]"
          >
            {groups.map((g) => (
              <div key={g.status}>
                <h3 className="mb-2.5 flex items-center gap-2 text-[13px] text-body">
                  <span aria-hidden className="size-2 rounded-full" style={{ background: g.status === "available" ? COLORS.available : COLORS.occupied }} />
                  {g.title}
                  <span className="h-px flex-1 bg-line" aria-hidden />
                  <span className="font-mono text-xs tabular-nums text-muted">{g.ids.length}</span>
                </h3>
                {g.ids.length === 0 ? (
                  <p className="text-sm text-muted">{t.none}</p>
                ) : (
                  <ul className="flex flex-wrap gap-2" aria-label={g.title}>
                    {g.ids.map((id, idx) => {
                      const sel = id === selectedId;
                      const avail = g.status === "available";
                      return (
                        <li key={id} className="rise" style={{ animationDelay: `${Math.min(idx, 20) * 18}ms` }}>
                          <button
                            type="button"
                            data-spot={id}
                            aria-pressed={sel}
                            aria-label={`${t.spot} ${id}, ${avail ? t.available : t.occupied}${lowConf.has(id) ? `, ${t.lowConfidence}` : ""}`}
                            onClick={() => {
                              window.clearTimeout(leaveTimer.current);
                              onPreview(null);
                              onSelect(sel ? null : id);
                            }}
                            onPointerEnter={(e) => e.pointerType === "mouse" && previewOn(id)}
                            onPointerLeave={(e) => e.pointerType === "mouse" && previewOff()}
                            className={`tag relative h-8 min-w-10 text-[13px] transition-[transform,background-color,border-color,box-shadow] duration-150 ease-[var(--ease-out)] hover:-translate-y-0.5 active:translate-y-0 ${
                              sel
                                ? "border-ink bg-ink text-white shadow-[0_6px_14px_rgb(16_43_30/0.3)]"
                                : avail
                                  ? "border-avail/45 bg-white/80 text-avail-ink shadow-[inset_0_1px_0_#fff,0_1px_2px_rgb(16_43_30/0.06)] hover:border-avail hover:bg-avail-soft"
                                  : "border-dashed border-occ/60 bg-white/70 text-occ-ink shadow-[inset_0_1px_0_#fff] hover:border-occ hover:bg-occ-soft"
                            }`}
                          >
                            {id}
                            {lowConf.has(id) && (
                              <span aria-hidden className="absolute -right-1 -top-1 grid size-3.5 place-items-center rounded-full bg-ink text-[9px] font-medium leading-none text-white">
                                ?
                              </span>
                            )}
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  );
}

/** Thin split of available vs occupied, so the panel opens with the answer */
function ShareBar({ available, occupied }: { available: number; occupied: number }) {
  const total = available + occupied;
  if (!total) return null;
  return (
    <div className="grow-x mt-4 flex h-1.5 gap-[2px]" aria-hidden>
      <span className="rounded-full" style={{ width: `${(100 * available) / total}%`, background: COLORS.available }} />
      <span className="rounded-full" style={{ width: `${(100 * occupied) / total}%`, background: COLORS.occupied }} />
    </div>
  );
}
