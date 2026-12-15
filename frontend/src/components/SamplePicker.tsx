import { useEffect, useRef, useState } from "react";
import { useLang } from "../i18n";
import { loadSamples, sampleUrl, type Sample } from "../samples";

interface Props {
  open: boolean;
  current: string | null;
  onClose: () => void;
  onPick: (sample: Sample) => void;
}

/** Modal grid of the stock CCTV frames in public/samples (all from the test splits). */
export function SamplePicker({ open, current, onClose, onPick }: Props) {
  const { t } = useLang();
  const ref = useRef<HTMLDialogElement>(null);
  const [samples, setSamples] = useState<Sample[] | null>(null);

  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) {
      d.showModal();
      loadSamples().then(setSamples);
    } else if (!open && d.open) d.close();
  }, [open]);

  return (
    <dialog
      ref={ref}
      aria-labelledby="sample-picker-title"
      onClose={onClose}
      onClick={(e) => e.target === e.currentTarget && onClose()}
      className="sample-dialog m-auto w-[min(920px,calc(100vw-32px))] max-h-[calc(100dvh-48px)] overflow-hidden rounded-2xl border border-white/70 bg-card p-0 text-ink shadow-[0_24px_64px_rgb(16_43_30/0.28)]"
    >
      <div className="flex max-h-[calc(100dvh-48px)] flex-col">
        <div className="flex items-start justify-between gap-4 px-5 pb-3 pt-5 sm:px-6">
          <div>
            <h2 id="sample-picker-title" className="text-base font-medium tracking-[-0.01em]">{t.pickSampleTitle}</h2>
            <p className="mt-1 text-xs text-muted">{t.pickSampleBody}</p>
          </div>
          <button type="button" onClick={onClose} aria-label={t.close} className="grid size-8 shrink-0 place-items-center rounded-lg text-muted transition-colors duration-150 hover:bg-raised hover:text-ink">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" aria-hidden>
              <path d="M6 6l12 12M18 6L6 18" />
            </svg>
          </button>
        </div>

        <div className="scroll-soft overflow-y-auto px-5 pb-4 sm:px-6">
          {samples === null ? (
            <p className="py-8 text-center text-sm text-muted">{t.sampleLoading}</p>
          ) : samples.length === 0 ? (
            <p className="py-8 text-center text-sm text-muted">{t.errors.sample_unavailable}</p>
          ) : (
            <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
              {samples.map((s) => {
                const isCurrent = s.file === current;
                const weather = t.weather[s.weather] ?? s.weather;
                return (
                  <li key={s.file}>
                    <button
                      type="button"
                      onClick={() => onPick(s)}
                      aria-label={`${s.camera}, ${weather}, ${s.heldOut ? t.samplesHeldOut : t.samplesSeen}`}
                      aria-current={isCurrent || undefined}
                      className={`block w-full overflow-hidden rounded-xl border bg-white/70 text-left transition-[transform,box-shadow,border-color] duration-200 ease-[var(--ease-out)] hover:-translate-y-0.5 hover:shadow-[0_10px_24px_rgb(16_43_30/0.12)] ${
                        isCurrent ? "border-ink" : "border-line"
                      }`}
                    >
                      <span className="block aspect-[4/3] overflow-hidden bg-raised">
                        <img src={sampleUrl(s.thumb)} alt="" loading="lazy" width={320} height={240} className="size-full object-cover" />
                      </span>
                      <span className="block space-y-1 px-3 py-2">
                        <span className="block text-xs font-medium">{s.camera}</span>
                        <span className="flex items-center justify-between gap-2">
                          <span className="min-w-0 truncate text-xs text-muted">{isCurrent ? t.sampleCurrent : weather}</span>
                          <span className={`shrink-0 whitespace-nowrap rounded-md px-1.5 py-0.5 font-mono text-[11px] ${s.heldOut ? "bg-ink text-white" : "bg-raised text-body"}`}>
                          {s.heldOut ? t.samplesHeldOut : t.samplesSeen}
                          </span>
                        </span>
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <p className="border-t border-line px-5 py-3 text-[11px] leading-relaxed text-muted sm:px-6">{t.samplesCredit}</p>
      </div>
    </dialog>
  );
}
