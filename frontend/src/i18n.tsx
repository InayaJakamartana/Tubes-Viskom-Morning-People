import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { ErrorCode, ViewReason } from "./types";

export type Lang = "en" | "id";

const en = {
  appName: "ParkSpot",
  tagline: "Parking availability from a single photo",
  langLabel: "Language",
  navAnalyze: "Analyze",
  navSummary: "Summary",
  newPhoto: "New photo",

  // image panel
  emptyTitle: "Add a photo of a parking lot",
  emptyBody: "Every stall the model finds is marked available or occupied and numbered on the photo.",
  emptyTip: "Works best when the stalls and their painted lines are visible",
  dropHint: "or drop an image here",
  fileSpec: "JPG, PNG, WEBP · max 10 MB",
  upload: "Upload photo",
  howTitle: "How to read a result",
  howAvailable: "Solid outline. The stall looks free.",
  howOccupied: "Dashed outline. A vehicle is in the stall.",
  howLow: "The model is unsure. Check it by eye.",
  howNumberTitle: "Stall number",
  howNumber: "Numbered by row, top to bottom, left to right.",
  step1: "Upload a photo of a parking lot",
  step2: "The model finds and numbers each stall",
  step3: "Review the list and the summary",
  trySample: "Try a sample photo",
  pickSampleTitle: "Choose a sample photo",
  pickSampleBody: "CCTV frames from the test sets. The model never trained on these photos.",
  sampleCurrent: "Shown now",
  close: "Close",
  sampleLoading: "Loading sample",
  anotherSample: "Choose another sample",
  sampleLabel: "Sample photo",
  viewWarnTitle: "This photo does not look like a CCTV view",
  viewWarnBody:
    "The model was trained on fixed, elevated CCTV cameras looking across a lot. On other views it may miss stalls or mark them wrongly, so check the result by eye.",
  viewReasons: {
    aerial_camera: "It was taken with a drone camera. Straight-down views are not in the training data.",
    phone_camera: "It was taken with a phone camera, usually from ground level.",
    portrait: "It is taller than it is wide. CCTV frames are landscape.",
    weak_detection: "Few stalls were found, or almost all of them with low confidence.",
  } satisfies Record<ViewReason, string>,
  samplesHeldOut: "New camera",
  samplesSeen: "New day",
  samplesCredit: "Photos: CNRPark-EXT (Amato et al., 2017, ODbL) and PKLot (Almeida et al., 2015, CC BY 4.0), via MetaPKLot.",
  weather: { sunny: "Sunny", overcast: "Overcast", rainy: "Rainy", cloudy: "Cloudy" } as Record<string, string>,
  analyzing: "Analyzing photo",
  analyzingBody: "Finding parking stalls",
  photo: "Photo",
  resultAlt: "Analyzed parking lot photo",
  limitationNote:
    "Results are best on surveillance-style views of a lot. Night, fisheye or very unusual angles can fail completely. Check spots marked “low confidence” by eye.",
  demoBanner: "Demo mode: these boxes are synthetic, not model output. Set MODEL_PATH to the trained weights for real results.",
  legend: "Legend",
  legendAvailable: "Available (solid outline)",
  legendOccupied: "Occupied (dashed outline)",

  // filters
  filterLabel: "Show",
  all: "All",
  available: "Available",
  occupied: "Occupied",

  // suggested spots
  suggested: "Stalls",
  availableSpots: "Available",
  occupiedSpots: "Occupied",
  noPhotoYet: "No photo yet",
  none: "None",
  selectSpotHint: "Select a number to find the stall on the photo",
  spot: "Spot",

  // dashboard
  dashboard: "Summary",
  thisPhotoOnly: "Current photo only",
  totalSpots: "Stalls found",
  lotOccupancy: "Occupancy",
  occupiedOfTotal: (o: number, t: number) => `${o} of ${t} stalls found are occupied`,
  split: "Available vs occupied",
  spotTable: "All stalls",
  colSpot: "Stall",
  colStatus: "Status",
  colConfidence: "Confidence",
  confidenceShort: (p: number) => `${p}% confidence`,
  lowConfidence: "Low confidence",
  sortBy: (c: string) => `Sort by ${c}`,
  analysisInfo: "Analysis",
  inferenceTime: "Inference time",
  imageSize: "Image size",
  confThreshold: "Confidence threshold",
  lowConfSpots: "Low-confidence stalls",
  lowConfBelow: (v: number) => `below ${Math.round(v * 100)}%`,
  model: "Model",
  nms: "Post-processing",
  nmsFree: "NMS-free (one-to-one head)",
  nmsOn: "with NMS",
  download: "Download annotated image",
  analyzeAnother: "Analyze another photo",

  // errors
  errorTitle: "Something went wrong",
  retry: "Try again",
  chooseAnother: "Choose another photo",
  errors: {
    unsupported_type: "This file type is not supported. Use a JPG, PNG or WEBP image.",
    file_too_large: "The file is too large. The limit is 10 MB.",
    invalid_image: "The file could not be read as an image.",
    empty_file: "The file is empty.",
    model_unavailable: "The detection model is not loaded on the server.",
    backend_unreachable: "Cannot reach the analysis server. Check that the backend is running and try again.",
    no_stalls: "The model did not recognize a parking lot in this photo. Try another angle, or a photo where the stalls and their lines are visible.",
    sample_unavailable: "The sample photo could not be loaded. Try again.",
    unknown: "An unexpected error occurred.",
  } satisfies Record<ErrorCode, string>,
};

type Dict = typeof en;

const id: Dict = {
  appName: "ParkSpot",
  tagline: "Ketersediaan parkir dari satu foto",
  langLabel: "Bahasa",
  navAnalyze: "Analisis",
  navSummary: "Ringkasan",
  newPhoto: "Foto baru",

  emptyTitle: "Tambahkan foto area parkir",
  emptyBody: "Setiap slot yang ditemukan model ditandai kosong atau terisi dan diberi nomor di foto.",
  emptyTip: "Paling baik jika slot dan garis catnya terlihat",
  dropHint: "atau seret gambar ke sini",
  fileSpec: "JPG, PNG, WEBP · maks 10 MB",
  upload: "Unggah foto",
  howTitle: "Cara membaca hasil",
  howAvailable: "Garis penuh. Slot terlihat kosong.",
  howOccupied: "Garis putus-putus. Ada kendaraan di slot.",
  howLow: "Model ragu. Periksa langsung.",
  howNumberTitle: "Nomor slot",
  howNumber: "Diberi nomor per baris, atas ke bawah, kiri ke kanan.",
  step1: "Unggah foto area parkir",
  step2: "Model menemukan dan memberi nomor tiap slot",
  step3: "Tinjau daftar dan ringkasan",
  trySample: "Coba foto contoh",
  pickSampleTitle: "Pilih foto contoh",
  pickSampleBody: "Rekaman CCTV dari set pengujian. Model tidak pernah dilatih dengan foto-foto ini.",
  sampleCurrent: "Sedang ditampilkan",
  close: "Tutup",
  sampleLoading: "Memuat contoh",
  anotherSample: "Pilih contoh lain",
  sampleLabel: "Foto contoh",
  viewWarnTitle: "Foto ini tidak tampak seperti tampilan CCTV",
  viewWarnBody:
    "Model dilatih dengan kamera CCTV tetap yang dipasang tinggi dan mengarah ke area parkir. Pada sudut lain, model bisa melewatkan slot atau salah menandainya, jadi periksa hasilnya secara langsung.",
  viewReasons: {
    aerial_camera: "Foto diambil dengan kamera drone. Tampilan tegak lurus dari atas tidak ada di data pelatihan.",
    phone_camera: "Foto diambil dengan kamera ponsel, biasanya dari permukaan tanah.",
    portrait: "Foto lebih tinggi daripada lebarnya. Rekaman CCTV berformat lanskap.",
    weak_detection: "Hanya sedikit slot yang ditemukan, atau hampir semuanya dengan keyakinan rendah.",
  } satisfies Record<ViewReason, string>,
  samplesHeldOut: "Kamera baru",
  samplesSeen: "Hari baru",
  samplesCredit: "Foto: CNRPark-EXT (Amato dkk., 2017, ODbL) dan PKLot (Almeida dkk., 2015, CC BY 4.0), melalui MetaPKLot.",
  weather: { sunny: "Cerah", overcast: "Mendung", rainy: "Hujan", cloudy: "Berawan" } as Record<string, string>,
  analyzing: "Menganalisis foto",
  analyzingBody: "Mencari slot parkir",
  photo: "Foto",
  resultAlt: "Foto area parkir yang dianalisis",
  limitationNote:
    "Hasil paling baik pada sudut pandang ala kamera pengawas. Malam hari, lensa fisheye, atau sudut yang sangat tidak biasa bisa gagal total. Periksa slot bertanda “keyakinan rendah” secara langsung.",
  demoBanner: "Mode demo: kotak ini sintetis, bukan hasil model. Atur MODEL_PATH ke bobot hasil training untuk hasil asli.",
  legend: "Keterangan",
  legendAvailable: "Kosong (garis penuh)",
  legendOccupied: "Terisi (garis putus-putus)",

  filterLabel: "Tampilkan",
  all: "Semua",
  available: "Kosong",
  occupied: "Terisi",

  suggested: "Slot",
  availableSpots: "Kosong",
  occupiedSpots: "Terisi",
  noPhotoYet: "Belum ada foto",
  none: "Tidak ada",
  selectSpotHint: "Pilih nomor untuk menemukan slotnya di foto",
  spot: "Slot",

  dashboard: "Ringkasan",
  thisPhotoOnly: "Foto ini saja",
  totalSpots: "Slot ditemukan",
  lotOccupancy: "Keterisian",
  occupiedOfTotal: (o, t) => `${o} dari ${t} slot yang ditemukan terisi`,
  split: "Kosong vs terisi",
  spotTable: "Semua slot",
  colSpot: "Slot",
  colStatus: "Status",
  colConfidence: "Keyakinan",
  confidenceShort: (p: number) => `keyakinan ${p}%`,
  lowConfidence: "Keyakinan rendah",
  sortBy: (c) => `Urutkan menurut ${c}`,
  analysisInfo: "Analisis",
  inferenceTime: "Waktu inferensi",
  imageSize: "Ukuran gambar",
  confThreshold: "Ambang keyakinan",
  lowConfSpots: "Slot keyakinan rendah",
  lowConfBelow: (v) => `di bawah ${Math.round(v * 100)}%`,
  model: "Model",
  nms: "Pasca-proses",
  nmsFree: "Tanpa NMS (head one-to-one)",
  nmsOn: "dengan NMS",
  download: "Unduh gambar beranotasi",
  analyzeAnother: "Analisis foto lain",

  errorTitle: "Terjadi kesalahan",
  retry: "Coba lagi",
  chooseAnother: "Pilih foto lain",
  errors: {
    unsupported_type: "Jenis file tidak didukung. Gunakan gambar JPG, PNG, atau WEBP.",
    file_too_large: "File terlalu besar. Batasnya 10 MB.",
    invalid_image: "File tidak dapat dibaca sebagai gambar.",
    empty_file: "File kosong.",
    model_unavailable: "Model deteksi belum dimuat di server.",
    backend_unreachable: "Server analisis tidak dapat dihubungi. Pastikan backend berjalan, lalu coba lagi.",
    no_stalls: "Model tidak mengenali area parkir di foto ini. Coba sudut lain, atau foto yang memperlihatkan slot dan garisnya.",
    sample_unavailable: "Foto contoh gagal dimuat. Coba lagi.",
    unknown: "Terjadi kesalahan yang tidak terduga.",
  },
};

const dicts: Record<Lang, Dict> = { en, id };

interface LangCtx {
  lang: Lang;
  setLang: (l: Lang) => void;
  t: Dict;
}

const Ctx = createContext<LangCtx | null>(null);

function initialLang(): Lang {
  const saved = localStorage.getItem("lang");
  if (saved === "en" || saved === "id") return saved;
  return navigator.language?.toLowerCase().startsWith("id") ? "id" : "en";
}

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLang] = useState<Lang>(initialLang);
  useEffect(() => {
    localStorage.setItem("lang", lang);
    document.documentElement.lang = lang;
  }, [lang]);
  const value = useMemo(() => ({ lang, setLang, t: dicts[lang] }), [lang]);
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useLang(): LangCtx {
  const v = useContext(Ctx);
  if (!v) throw new Error("useLang outside LangProvider");
  return v;
}

export function fmtNumber(n: number, lang: Lang, digits = 0): string {
  return n.toLocaleString(lang === "id" ? "id-ID" : "en-US", { maximumFractionDigits: digits, minimumFractionDigits: digits });
}
