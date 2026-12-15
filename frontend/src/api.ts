import type { AnalyzeResult, AppError, ErrorCode } from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "") ?? "";

export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];
export const MAX_BYTES = 10 * 1024 * 1024;

export class ApiError extends Error {
  constructor(public readonly appError: AppError) {
    super(appError.code);
  }
}

/** Client-side checks mirror the backend so the user gets an instant message. */
export function validateFile(file: Blob): AppError | null {
  if (file.type && !ACCEPTED_TYPES.includes(file.type)) return { code: "unsupported_type" };
  if (file.size > MAX_BYTES) return { code: "file_too_large" };
  if (file.size === 0) return { code: "empty_file" };
  return null;
}

const KNOWN: ErrorCode[] = ["unsupported_type", "file_too_large", "invalid_image", "empty_file", "model_unavailable"];

export async function analyzeImage(file: Blob, filename = "photo.jpg", signal?: AbortSignal): Promise<AnalyzeResult> {
  const body = new FormData();
  body.append("file", file, filename);
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/api/analyze`, { method: "POST", body, signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError({ code: "backend_unreachable" });
  }
  if (!res.ok) {
    let code: ErrorCode = res.status === 413 ? "file_too_large" : res.status === 415 ? "unsupported_type" : "unknown";
    let detail: string | undefined;
    try {
      const j = await res.json();
      if (KNOWN.includes(j?.detail?.code)) code = j.detail.code;
      detail = j?.detail?.message;
    } catch {
      if (res.status >= 502) code = "backend_unreachable";
    }
    throw new ApiError({ code, detail });
  }
  const data = (await res.json()) as AnalyzeResult;
  if (data.spots.length === 0) throw new ApiError({ code: "no_stalls" });
  return data;
}
