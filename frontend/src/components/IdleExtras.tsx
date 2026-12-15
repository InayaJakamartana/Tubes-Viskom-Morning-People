import { useLang } from "../i18n";
import { COLORS } from "../lib";

/** Shown under the dropzone before a photo is loaded: the key to reading a result, and the three steps. */
export function IdleExtras() {
  const { t } = useLang();
  const steps = [t.step1, t.step2, t.step3];
  return (
    <div className="space-y-6">
      <section aria-labelledby="how-heading" className="glass p-5 sm:p-6">
        <h2 id="how-heading" className="mb-5 text-base font-medium tracking-[-0.01em]">{t.howTitle}</h2>
        <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Key
            tint="rgb(22 163 74 / 0.14)" delay="0ms"
            tag={<span className="tag h-9 min-w-10 text-sm" style={{ borderColor: COLORS.available, background: COLORS.availableSoft, color: "#166534" }}>12</span>}
            title={t.available}
            body={t.howAvailable}
          />
          <Key
            tint="rgb(217 119 6 / 0.15)" delay="70ms"
            tag={<span className="tag h-9 min-w-10 border-dashed text-sm" style={{ borderColor: COLORS.occupied, background: COLORS.occupiedSoft, color: "#92400e" }}>7</span>}
            title={t.occupied}
            body={t.howOccupied}
          />
          <Key
            tint="rgb(20 35 27 / 0.07)" delay="140ms"
            tag={<span className="tag relative h-9 min-w-10 border-line bg-card text-sm text-ink">3<span aria-hidden className="absolute -right-1 -top-1 grid size-3.5 place-items-center rounded-full bg-ink text-[9px] leading-none text-white">?</span></span>}
            title={t.lowConfidence}
            body={t.howLow}
          />
          <Key tint="rgb(177 151 92 / 0.2)" delay="210ms" tag={<span className="tag h-9 min-w-10 border-line bg-card text-sm text-ink">24</span>} title={t.howNumberTitle} body={t.howNumber} />
        </ul>
      </section>

      <ol className="grid gap-3 sm:grid-cols-3">
        {steps.map((s, i) => (
          <li key={i} className="flex items-start gap-3 rounded-xl px-1 py-1">
            <span className="font-mono text-xs text-muted">{String(i + 1).padStart(2, "0")}</span>
            <p className="text-sm leading-relaxed text-body">{s}</p>
          </li>
        ))}
      </ol>
    </div>
  );
}

function Key({ tag, title, body, tint, delay }: { tag: React.ReactNode; title: string; body: string; tint: string; delay: string }) {
  return (
    <li
      className="rise group flex items-start gap-3 rounded-xl border border-white/70 p-4 transition-[transform,box-shadow] duration-200 ease-[var(--ease-out)] hover:-translate-y-0.5 hover:shadow-[0_10px_24px_rgb(16_43_30/0.12)]"
      style={{ background: `linear-gradient(160deg, ${tint}, rgb(255 255 255 / 0.35) 70%)`, animationDelay: delay }}
    >
      <span className="grid w-11 shrink-0 place-items-center pt-0.5">{tag}</span>
      <div>
        <p className="text-sm font-medium">{title}</p>
        <p className="mt-1 text-xs leading-relaxed text-body">{body}</p>
      </div>
    </li>
  );
}
