import { useRef, type KeyboardEvent } from "react";
import { useLang } from "../i18n";
import { COLORS } from "../lib";
import type { Filter } from "../types";

interface Props {
  value: Filter;
  onChange: (f: Filter) => void;
  counts: { all: number; available: number; occupied: number };
  disabled?: boolean;
}

const ORDER: Filter[] = ["all", "available", "occupied"];

/** WAI-ARIA tabs: arrow keys / Home / End move between tabs, selection follows focus. */
export function FilterTabs({ value, onChange, counts, disabled }: Props) {
  const { t } = useLang();
  const refs = useRef<(HTMLButtonElement | null)[]>([]);

  const onKey = (e: KeyboardEvent, i: number) => {
    let next = i;
    if (e.key === "ArrowRight" || e.key === "ArrowDown") next = (i + 1) % ORDER.length;
    else if (e.key === "ArrowLeft" || e.key === "ArrowUp") next = (i - 1 + ORDER.length) % ORDER.length;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = ORDER.length - 1;
    else return;
    e.preventDefault();
    onChange(ORDER[next]);
    refs.current[next]?.focus();
  };

  return (
    <div className="glass p-1.5">
      <div role="tablist" aria-label={t.filterLabel} className="grid grid-cols-[0.7fr_1fr_1fr] gap-0.5 rounded-[10px] bg-raised p-0.5">
        {ORDER.map((f, i) => {
          const selected = value === f;
          const label = f === "all" ? t.all : f === "available" ? t.available : t.occupied;
          return (
            <button
              key={f}
              ref={(el) => {
                refs.current[i] = el;
              }}
              role="tab"
              id={`tab-${f}`}
              aria-selected={selected}
              aria-controls="spot-panel"
              tabIndex={selected ? 0 : -1}
              disabled={disabled}
              onClick={() => onChange(f)}
              onKeyDown={(e) => onKey(e, i)}
              className={`flex flex-wrap items-center justify-center gap-x-1.5 rounded-lg px-1.5 py-2 text-sm transition-colors duration-150 disabled:opacity-60 ${
                selected ? "bg-card font-medium text-ink shadow-[0_1px_2px_rgb(26_26_24/0.08)]" : "text-body hover:text-ink"
              }`}
            >
              {f !== "all" && (
                <span
                  aria-hidden
                  className="size-2 rounded-full"
                  style={{ background: f === "available" ? COLORS.available : COLORS.occupied }}
                />
              )}
              <span>{label}</span>
              <span className="font-mono text-xs tabular-nums text-muted">{counts[f]}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
