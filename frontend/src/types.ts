export type Status = "available" | "occupied";
export type Filter = "all" | Status;

export interface Spot {
  id: number;
  status: Status;
  confidence: number;
  low_confidence: boolean;
  polygon: [number, number][];
}

export type ViewReason = "aerial_camera" | "phone_camera" | "portrait" | "weak_detection";

export interface AnalyzeResult {
  image: { width: number; height: number };
  spots: Spot[];
  summary: { total: number; available: number; occupied: number; occupancy_pct: number };
  available_ids: number[];
  occupied_ids: number[];
  inference_ms: number;
  conf_threshold: number;
  low_conf_threshold: number;
  nms_free: boolean;
  model: string;
  demo: boolean;
  view_check?: { likely_cctv: boolean; reasons: ViewReason[] };
}

export type ErrorCode =
  | "unsupported_type"
  | "file_too_large"
  | "invalid_image"
  | "empty_file"
  | "model_unavailable"
  | "backend_unreachable"
  | "no_stalls"
  | "sample_unavailable"
  | "unknown";

export interface AppError {
  code: ErrorCode;
  detail?: string;
}
