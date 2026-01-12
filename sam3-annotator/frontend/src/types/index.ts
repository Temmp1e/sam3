// API Types

export interface VideoInfo {
  name: string;
  path: string;
  width: number;
  height: number;
  fps: number;
  total_frames: number;
  duration_seconds: number;
}

export interface Category {
  id: number;
  name: string;
}

export interface FrameObjectResult {
  obj_id: number;
  category_name: string;
  color: string;
  bbox: [number, number, number, number]; // [x, y, w, h]
  mask_rle: {
    size: [number, number];
    counts: string;
  };
  area: number;
  score: number;
}

export interface FrameResult {
  frame_idx: number;
  objects: FrameObjectResult[];
}

export interface SessionState {
  session_id: string;
  video_name: string;
  current_frame_idx: number;
  total_frames: number;
  objects: ObjectInfo[];
  categories: Category[];
}

export interface ObjectInfo {
  obj_id: number;
  category_name: string;
  color: string;
  bbox?: [number, number, number, number];
  area?: number;
  score?: number;
}

// Request Types

export interface StartSessionRequest {
  video_name: string;
}

export interface TextPromptRequest {
  frame_idx: number;
  text: string;
  category_name?: string;
}

export interface ClickPromptRequest {
  frame_idx: number;
  obj_id: number;
  x: number;
  y: number;
  is_positive: boolean;
  category_name?: string;
}

export interface PropagateRequest {
  start_frame_idx: number;
  direction: 'forward' | 'backward' | 'both';
  max_frames?: number;
}

export interface ExportRequest {
  sample_fps: number;
  output_dir?: string;
  categories?: Category[];
}

// Response Types

export interface StartSessionResponse {
  session_id: string;
  video_info: VideoInfo;
}

export interface PromptResponse {
  frame_idx: number;
  objects: FrameObjectResult[];
}

export interface PropagateResponse {
  frame_count: number;
  frames: Record<string, FrameObjectResult[]>;
}

export interface ExportStatusResponse {
  task_id: string;
  status: 'pending' | 'running' | 'completed' | 'failed';
  progress: number;
  message?: string;
  output_path?: string;
}

// UI State Types

export type ToolMode = 'select' | 'positive' | 'negative';

export interface ClickPoint {
  x: number;
  y: number;
  isPositive: boolean;
  objId: number;
}
