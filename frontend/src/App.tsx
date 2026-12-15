import { useCallback, useEffect, useRef, useState } from "react";
import { analyzeImage, ApiError, validateFile } from "./api";
import { Dashboard, SummaryTiles } from "./components/Dashboard";
import { ParticleField } from "./components/ParticleField";
import { IdleExtras } from "./components/IdleExtras";
import { FilterTabs } from "./components/FilterTabs";
import { ImagePanel, type Phase } from "./components/ImagePanel";
import { SuggestedSpots } from "./components/SuggestedSpots";
import { useLang, type Lang } from "./i18n";
import { downloadAnnotated } from "./lib";
import { SamplePicker } from "./components/SamplePicker";
import { fetchSample, type Sample } from "./samples";
import type { AnalyzeResult, AppError, Filter } from "./types";

export default function App() {
  const { t, lang, setLang } = useLang();
  const [phase, setPhase] = useState<Phase>("idle");
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResult | null>(null);
  const [error, setError] = useState<AppError | null>(null);
  const [filter, setFilter] = useState<Filter>("all");
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [previewId, setPreviewId] = useState<number | null>(null);
  const [sample, setSample] = useState<Sample | null>(null);
  const [sampleBusy, setSampleBusy] = useState(false);
  const [pickerOpen, setPickerOpen] = useState(false);
  const lastInput = useRef<{ blob: Blob; name: string } | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const setUrl = useCallback((blob: Blob | null) => {
    setImageUrl((old) => {
      if (old) URL.revokeObjectURL(old);
      return blob ? URL.createObjectURL(blob) : null;
    });
  }, []);

  const fail = useCallback((e: AppError) => {
    setError(e);
    setResult(null);
    setSelectedId(null);
    setPreviewId(null);
    setFilter("all");
    setPhase("error");
  }, []);

  const analyze = useCallback(
    async (blob: Blob, name: string) => {
      const invalid = validateFile(blob);
      if (invalid) {
        lastInput.current = null;
        return fail(invalid);
      }
      lastInput.current = { blob, name };
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setUrl(blob);
      setResult(null);
      setError(null);
      setSelectedId(null);
      setPreviewId(null);
      setFilter("all");
      setPhase("analyzing");
      try {
        const r = await analyzeImage(blob, name, ctrl.signal);
        if (ctrl.signal.aborted) return;
        setResult(r);
        setPhase("result");
      } catch (e) {
        if ((e as Error).name === "AbortError") return;
        fail(e instanceof ApiError ? e.appError : { code: "unknown" });
      }
    },
    [fail, setUrl],
  );

  const trySample = useCallback(
    async (s: Sample) => {
      setPickerOpen(false);
      setSampleBusy(true);
      try {
        const blob = await fetchSample(s);
        setSample(s);
        await analyze(blob, s.file);
      } catch {
        setSample(null);
        fail({ code: "sample_unavailable" });
      } finally {
        setSampleBusy(false);
      }
    },
    [analyze, fail],
  );

  const reset = useCallback(() => {
    abortRef.current?.abort();
    setSample(null);
    lastInput.current = null;
    setUrl(null);
    setResult(null);
    setError(null);
    setSelectedId(null);
    setPreviewId(null);
    setFilter("all");
    setPhase("idle");
  }, [setUrl]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const retry =
    error && lastInput.current && error.code !== "unsupported_type" && error.code !== "file_too_large"
      ? () => analyze(lastInput.current!.blob, lastInput.current!.name)
      : null;

  const counts = {
    all: result?.summary.total ?? 0,
    available: result?.summary.available ?? 0,
    occupied: result?.summary.occupied ?? 0,
  };

  const showResult = phase === "analyzing" || phase === "result";
  const panel = (
    <ImagePanel
      phase={phase}
      imageUrl={imageUrl}
      result={result}
      error={error}
      filter={filter}
      selectedId={selectedId}
      previewId={previewId}
      onSelect={setSelectedId}
      onFile={(f) => {
        setSample(null);
        analyze(f, f.name);
      }}
      sample={sample}
      sampleBusy={sampleBusy}
      onSample={() => setPickerOpen(true)}
      onRetry={retry}
      onReset={reset}
    />
  );

  return (
    <>
      <ParticleField />
      <SamplePicker open={pickerOpen} current={sample?.file ?? null} onClose={() => setPickerOpen(false)} onPick={trySample} />
      <svg width="0" height="0" aria-hidden className="absolute">
        <filter id="lens" x="0" y="0" width="100%" height="100%" colorInterpolationFilters="sRGB">
          <feTurbulence type="fractalNoise" baseFrequency="0.006 0.01" numOctaves="2" seed="3" result="n" />
          <feDisplacementMap in="SourceGraphic" in2="n" scale="12" xChannelSelector="R" yChannelSelector="G" />
        </filter>
      </svg>
      <header className="glass-lens sticky top-0 z-30 !rounded-none border-x-0 border-t-0">
        <div className="mx-auto flex h-14 max-w-[1280px] items-center gap-6 px-4 sm:px-6 lg:px-8">
          <a href="#top" className="flex items-center gap-2.5">
            <Mark />
            <span className="text-[15px] font-medium tracking-[-0.01em]">{t.appName}</span>
          </a>
          <nav aria-label="Primary" className="hidden items-center gap-1 sm:flex">
            {[
              { href: "#photo", label: t.navAnalyze },
              ...(result ? [{ href: "#summary", label: t.navSummary }] : []),
            ].map((l) => (
              <a key={l.href} href={l.href} className="rounded-lg px-3 py-1.5 text-sm text-body transition-colors duration-150 hover:bg-raised hover:text-ink">
                {l.label}
              </a>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-3">
            {phase !== "idle" && (
              <button type="button" className="btn-secondary !h-8 !px-3" onClick={reset}>
                {t.newPhoto}
              </button>
            )}
            <div role="group" aria-label={t.langLabel} className="glass-btn flex rounded-[10px] border border-white/70 p-0.5">
              {(["en", "id"] as Lang[]).map((l) => (
                <button
                  key={l}
                  type="button"
                  aria-pressed={lang === l}
                  onClick={() => setLang(l)}
                  className={`h-7 rounded-lg px-2.5 font-mono text-xs transition-colors duration-150 ${lang === l ? "bg-ink text-white" : "text-muted hover:text-ink"}`}
                >
                  {l.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
        </div>
      </header>

    <div id="top" className="relative z-10 mx-auto max-w-[1280px] px-4 pb-20 pt-8 sm:px-6 lg:px-8">
      {showResult ? (
        <h1 className="mb-6 text-2xl font-medium tracking-[-0.02em] sm:text-3xl">{t.tagline}</h1>
      ) : (
        <div className="mx-auto mb-8 max-w-2xl text-center">
          <h1 className="text-4xl font-medium tracking-[-0.03em] sm:text-5xl sm:leading-[1.05]">{t.tagline}</h1>
        </div>
      )}

      <main className="rise space-y-8">
        {showResult ? (
          <div className="grid gap-4 lg:grid-cols-[340px_1fr] lg:gap-6">
            <aside className="order-2 space-y-4 self-start lg:sticky lg:top-[72px] lg:order-1">
              <FilterTabs value={filter} onChange={setFilter} counts={counts} disabled={!result} />
              <SuggestedSpots result={result} filter={filter} selectedId={selectedId} onSelect={setSelectedId} onPreview={setPreviewId} />
            </aside>
            <div id="photo" className="order-1 min-w-0 scroll-mt-20 space-y-4 lg:order-2">
              {panel}
              {result && <SummaryTiles result={result} />}
            </div>
          </div>
        ) : (
          <>
            <div id="photo" className="mx-auto max-w-4xl scroll-mt-20">{panel}</div>
            {phase === "idle" && <div className="mx-auto max-w-4xl"><IdleExtras /></div>}
          </>
        )}

        {result && (
          <Dashboard
            result={result}
            selectedId={selectedId}
            onSelect={setSelectedId}
            onDownload={() => imageUrl && downloadAnnotated(imageUrl, result, { available: t.available, occupied: t.occupied, total: t.totalSpots })}
            onReset={reset}
          />
        )}
      </main>
    </div>
    </>
  );
}

/** Flat mark: three painted stall lines, the middle bay filled */
function Mark() {
  return (
    <svg width="32" height="32" viewBox="0 0 32 32" aria-hidden>
      <rect width="32" height="32" rx="8" fill="#14231b" />
      <path d="M9 22V10M16 22V10M23 22V10" stroke="#fdfdfc" strokeWidth="1.5" strokeLinecap="round" />
      <rect x="10.5" y="13" width="4" height="6" rx="1" fill="#d97706" />
    </svg>
  );
}
