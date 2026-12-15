/** Stock CCTV frames from public/samples (all from the test splits; sources and licences in its README). */
export type Sample = { file: string; thumb: string; camera: string; weather: string; split: string; heldOut: boolean };

const BASE = `${import.meta.env.BASE_URL}samples/`;
let manifest: Promise<Sample[]> | null = null;

export function loadSamples(): Promise<Sample[]> {
  manifest ??= fetch(`${BASE}manifest.json`)
    .then((r) => (r.ok ? r.json() : null))
    .then((j) => (Array.isArray(j?.samples) ? (j.samples as Sample[]) : []))
    .catch(() => {
      manifest = null; // allow a retry later
      return [];
    });
  return manifest;
}

export const sampleUrl = (file: string) => `${BASE}${file}`;

/** The chosen sample's image as a Blob, ready for analyzeImage. */
export async function fetchSample(sample: Sample): Promise<Blob> {
  const r = await fetch(sampleUrl(sample.file));
  if (!r.ok) throw new Error(String(r.status));
  return r.blob();
}
