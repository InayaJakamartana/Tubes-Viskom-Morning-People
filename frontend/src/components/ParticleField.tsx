import { useEffect, useRef } from "react";

interface Blob {
  cx: number; // anchor, as a fraction of the viewport
  cy: number;
  r: number; // radius as a fraction of the shorter side
  rgb: [number, number, number];
  a: number;
  sx: number; // orbit speed
  sy: number;
  ox: number; // orbit size, fraction of the viewport
  oy: number;
  phase: number;
  squash: number;
}

interface Bokeh {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  a: number;
  phase: number;
  depth: number;
}

/** Palette: forest green, gold, deep green and sand in the corners, cream in the middle. Each field drifts and morphs on its own clock. */
const BLOBS: Blob[] = [
  { cx: 0.02, cy: 0.02, r: 0.85, rgb: [40, 110, 78], a: 0.8, sx: 0.00007, sy: 0.00009, ox: 0.1, oy: 0.08, phase: 0.2, squash: 0.85 }, // top left: forest green, lifted from 375D4B
  { cx: 0.98, cy: 0.04, r: 0.82, rgb: [206, 160, 62], a: 0.78, sx: 0.00009, sy: 0.00006, ox: 0.08, oy: 0.12, phase: 2.1, squash: 1.1 }, // top right: gold, lifted from B1975C
  { cx: 0.02, cy: 0.98, r: 0.85, rgb: [16, 70, 44], a: 0.66, sx: 0.00008, sy: 0.00007, ox: 0.12, oy: 0.08, phase: 1.1, squash: 1.15 }, // bottom left: deep green
  { cx: 0.98, cy: 0.96, r: 0.82, rgb: [232, 196, 120], a: 0.8, sx: 0.00007, sy: 0.00008, ox: 0.1, oy: 0.1, phase: 5.3, squash: 0.9 }, // bottom right: sand-gold
  { cx: 0.12, cy: 0.5, r: 0.5, rgb: [70, 140, 100], a: 0.42, sx: 0.00006, sy: 0.0001, ox: 0.1, oy: 0.14, phase: 4.0, squash: 1.1 }, // left mid: fresh green
  { cx: 0.88, cy: 0.52, r: 0.5, rgb: [214, 170, 80], a: 0.42, sx: 0.0001, sy: 0.00006, ox: 0.1, oy: 0.14, phase: 3.3, squash: 0.95 }, // right mid: warm gold
  { cx: 0.5, cy: 0.5, r: 0.42, rgb: [244, 238, 216], a: 0.5, sx: 0.00007, sy: 0.00008, ox: 0.14, oy: 0.1, phase: 6.1, squash: 1 }, // center: cream light
];

/**
 * Background for the glass UI: large palette color fields, one hue per corner, that drift and morph
 * slowly, plus soft bokeh circles floating above them. The glass panels blur and bend this color.
 * Pauses when the tab is hidden and stays still for users who prefer reduced motion.
 */
export function ParticleField() {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
    let w = 0;
    let h = 0;
    let raf = 0;
    let last = 0;
    let bokeh: Bokeh[] = [];
    const pointer = { x: 0.5, y: 0.5, tx: 0.5, ty: 0.5 }; // eased, as fractions of the viewport
    const rand = (a: number, b: number) => a + Math.random() * (b - a);

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      w = window.innerWidth;
      h = window.innerHeight;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const n = Math.max(14, Math.min(40, Math.round((w * h) / 40000)));
      bokeh = Array.from({ length: n }, () => ({
        x: rand(0, w),
        y: rand(0, h),
        vx: rand(-0.06, 0.06),
        vy: rand(-0.12, -0.02),
        r: rand(5, 26),
        a: rand(0.18, 0.46),
        phase: rand(0, Math.PI * 2),
        depth: rand(0.4, 1.6),
      }));
      if (reduce.matches) draw(0);
    };

    const draw = (t: number) => {
      ctx.clearRect(0, 0, w, h);
      const base = Math.min(w, h);
      const px = (pointer.x - 0.5) * 2;
      const py = (pointer.y - 0.5) * 2;

      for (const b of BLOBS) {
        const x = (b.cx + Math.sin(t * b.sx + b.phase) * b.ox + px * 0.02) * w;
        const y = (b.cy + Math.cos(t * b.sy + b.phase * 1.3) * b.oy + py * 0.02) * h;
        const breathe = 1 + 0.12 * Math.sin(t * 0.00018 + b.phase * 2);
        const r = b.r * base * breathe;
        const [R, G, B] = b.rgb;
        ctx.save();
        ctx.translate(x, y);
        ctx.scale(1, b.squash + 0.12 * Math.sin(t * 0.00012 + b.phase));
        const g = ctx.createRadialGradient(0, 0, 0, 0, 0, r);
        g.addColorStop(0, `rgba(${R}, ${G}, ${B}, ${b.a})`);
        g.addColorStop(0.5, `rgba(${R}, ${G}, ${B}, ${b.a * 0.42})`);
        g.addColorStop(1, `rgba(${R}, ${G}, ${B}, 0)`);
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(0, 0, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      for (const o of bokeh) {
        const x = o.x + px * 14 * o.depth;
        const y = o.y + py * 10 * o.depth;
        const tw = 0.7 + 0.3 * Math.sin(t / 2400 + o.phase);
        const g = ctx.createRadialGradient(x, y, 0, x, y, o.r);
        g.addColorStop(0, `rgba(255, 255, 255, ${o.a * tw})`);
        g.addColorStop(0.5, `rgba(255, 255, 255, ${o.a * tw * 0.35})`);
        g.addColorStop(1, "rgba(255, 255, 255, 0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(x, y, o.r, 0, Math.PI * 2);
        ctx.fill();
      }
    };

    const step = (now: number) => {
      raf = requestAnimationFrame(step);
      const dt = Math.min(48, now - (last || now));
      last = now;
      const k = dt / 16.7;
      pointer.x += (pointer.tx - pointer.x) * 0.04 * k;
      pointer.y += (pointer.ty - pointer.y) * 0.04 * k;
      for (const o of bokeh) {
        o.x += o.vx * k;
        o.y += o.vy * k;
        if (o.y < -o.r) {
          o.y = h + o.r;
          o.x = rand(0, w);
        }
        if (o.x < -o.r) o.x = w + o.r;
        else if (o.x > w + o.r) o.x = -o.r;
      }
      draw(now);
    };

    const start = () => {
      if (reduce.matches || raf) return;
      last = 0;
      raf = requestAnimationFrame(step);
    };
    const stop = () => {
      cancelAnimationFrame(raf);
      raf = 0;
    };
    const onVis = () => (document.hidden ? stop() : start());
    const onMove = (e: PointerEvent) => {
      pointer.tx = e.clientX / w;
      pointer.ty = e.clientY / h;
    };
    const onMotion = () => {
      stop();
      if (reduce.matches) draw(0);
      else start();
    };

    resize();
    start();
    window.addEventListener("resize", resize);
    window.addEventListener("pointermove", onMove, { passive: true });
    document.addEventListener("visibilitychange", onVis);
    reduce.addEventListener("change", onMotion);
    return () => {
      stop();
      window.removeEventListener("resize", resize);
      window.removeEventListener("pointermove", onMove);
      document.removeEventListener("visibilitychange", onVis);
      reduce.removeEventListener("change", onMotion);
    };
  }, []);

  return <canvas ref={ref} aria-hidden className="pointer-events-none fixed inset-0 z-0" />;
}
