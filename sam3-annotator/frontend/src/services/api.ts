import axios from 'axios';
import type {
  VideoInfo,
  Category,
  FrameResult,
  StartSessionRequest,
  StartSessionResponse,
  TextPromptRequest,
  ClickPromptRequest,
  PropagateRequest,
  PropagateResponse,
  PromptResponse,
  ExportRequest,
  ExportStatusResponse,
} from '../types';

// API base URL - change this to your server's public IP
const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8888';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 300000, // 5 minutes timeout for long operations
});

// ============== Video APIs ==============

export async function getVideoList(): Promise<VideoInfo[]> {
  const response = await api.get<{ videos: VideoInfo[] }>('/api/videos');
  return response.data.videos;
}

export async function getVideoInfo(videoName: string): Promise<VideoInfo> {
  const response = await api.get<VideoInfo>(`/api/videos/${videoName}/info`);
  return response.data;
}

export function getFrameUrl(videoName: string, frameIdx: number, quality = 85): string {
  return `${API_BASE_URL}/api/videos/${encodeURIComponent(videoName)}/frame/${frameIdx}?quality=${quality}`;
}

// ============== Session APIs ==============

export async function startSession(request: StartSessionRequest): Promise<StartSessionResponse> {
  const response = await api.post<StartSessionResponse>('/api/session/start', request);
  return response.data;
}

export async function closeSession(sessionId: string): Promise<void> {
  await api.delete(`/api/session/${sessionId}`);
}

export async function resetSession(sessionId: string): Promise<void> {
  await api.post(`/api/session/${sessionId}/reset`);
}

// ============== Prompt APIs ==============

export async function addTextPrompt(
  sessionId: string,
  request: TextPromptRequest
): Promise<PromptResponse> {
  const response = await api.post<PromptResponse>(
    `/api/session/${sessionId}/prompt/text`,
    request
  );
  return response.data;
}

export async function addClickPrompt(
  sessionId: string,
  request: ClickPromptRequest
): Promise<PromptResponse> {
  const response = await api.post<PromptResponse>(
    `/api/session/${sessionId}/prompt/click`,
    request
  );
  return response.data;
}

// ============== Object APIs ==============

export async function removeObject(sessionId: string, objId: number): Promise<void> {
  await api.delete(`/api/session/${sessionId}/object/${objId}`);
}

export async function setObjectCategory(
  sessionId: string,
  objId: number,
  categoryName: string
): Promise<void> {
  await api.put(
    `/api/session/${sessionId}/object/${objId}/category`,
    null,
    { params: { category_name: categoryName } }
  );
}

// ============== Propagation APIs ==============

export async function propagate(
  sessionId: string,
  request: PropagateRequest
): Promise<PropagateResponse> {
  const response = await api.post<PropagateResponse>(
    `/api/session/${sessionId}/propagate`,
    request
  );
  return response.data;
}

// ============== Frame Result APIs ==============

export async function getFrameResult(
  sessionId: string,
  frameIdx: number
): Promise<FrameResult> {
  const response = await api.get<FrameResult>(
    `/api/session/${sessionId}/frame/${frameIdx}/result`
  );
  return response.data;
}

export function getFrameWithMasksUrl(
  sessionId: string,
  frameIdx: number,
  videoName: string,
  alpha = 0.5,
  quality = 85
): string {
  return `${API_BASE_URL}/api/session/${sessionId}/frame/${frameIdx}/image?video_name=${encodeURIComponent(videoName)}&alpha=${alpha}&quality=${quality}`;
}

// ============== Category APIs ==============

export async function getCategories(sessionId: string): Promise<Category[]> {
  const response = await api.get<{ categories: Category[] }>(
    `/api/session/${sessionId}/categories`
  );
  return response.data.categories;
}

export async function updateCategories(
  sessionId: string,
  categories: Category[]
): Promise<void> {
  await api.put(`/api/session/${sessionId}/categories`, { categories });
}

// ============== Export APIs ==============

export async function startExport(
  sessionId: string,
  videoName: string,
  request: ExportRequest
): Promise<ExportStatusResponse> {
  const response = await api.post<ExportStatusResponse>(
    `/api/export/${sessionId}`,
    request,
    { params: { video_name: videoName } }
  );
  return response.data;
}

export async function getExportStatus(taskId: string): Promise<ExportStatusResponse> {
  const response = await api.get<ExportStatusResponse>(`/api/export/${taskId}/status`);
  return response.data;
}

export default api;
