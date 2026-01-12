import { create } from 'zustand';
import type {
  VideoInfo,
  Category,
  FrameObjectResult,
  ObjectInfo,
  ToolMode,
  ClickPoint,
} from '../types';

interface AnnotationState {
  // Session state
  sessionId: string | null;
  videoInfo: VideoInfo | null;
  isLoading: boolean;
  error: string | null;

  // Frame navigation
  currentFrameIdx: number;
  totalFrames: number;
  isPlaying: boolean;
  playbackSpeed: number;

  // Annotation state
  objects: ObjectInfo[];
  currentObjId: number | null;
  nextObjId: number;
  frameResults: Record<number, FrameObjectResult[]>;

  // Tool state
  toolMode: ToolMode;
  pendingClicks: ClickPoint[];

  // Categories
  categories: Category[];

  // Export state
  exportTaskId: string | null;
  exportProgress: number;
  exportStatus: string;

  // Actions
  setSession: (sessionId: string, videoInfo: VideoInfo) => void;
  clearSession: () => void;
  setLoading: (loading: boolean) => void;
  setError: (error: string | null) => void;

  setCurrentFrame: (frameIdx: number) => void;
  nextFrame: () => void;
  prevFrame: () => void;
  setPlaying: (playing: boolean) => void;
  setPlaybackSpeed: (speed: number) => void;

  addObject: (obj: ObjectInfo) => void;
  removeObject: (objId: number) => void;
  setCurrentObjId: (objId: number | null) => void;
  updateObjectCategory: (objId: number, categoryName: string) => void;
  setFrameResults: (frameIdx: number, results: FrameObjectResult[]) => void;
  setAllFrameResults: (results: Record<number, FrameObjectResult[]>) => void;

  setToolMode: (mode: ToolMode) => void;
  addPendingClick: (click: ClickPoint) => void;
  clearPendingClicks: () => void;

  setCategories: (categories: Category[]) => void;
  addCategory: (category: Category) => void;

  setExportStatus: (taskId: string | null, progress: number, status: string) => void;
}

const DEFAULT_CATEGORIES: Category[] = [
  { id: 1, name: 'curb' },
  { id: 2, name: 'road' },
  { id: 3, name: 'sidewalk' },
];

export const useAnnotationStore = create<AnnotationState>((set, get) => ({
  // Initial state
  sessionId: null,
  videoInfo: null,
  isLoading: false,
  error: null,

  currentFrameIdx: 0,
  totalFrames: 0,
  isPlaying: false,
  playbackSpeed: 1,

  objects: [],
  currentObjId: null,
  nextObjId: 1,
  frameResults: {},

  toolMode: 'positive',
  pendingClicks: [],

  categories: DEFAULT_CATEGORIES,

  exportTaskId: null,
  exportProgress: 0,
  exportStatus: '',

  // Actions
  setSession: (sessionId, videoInfo) =>
    set({
      sessionId,
      videoInfo,
      totalFrames: videoInfo.total_frames,
      currentFrameIdx: 0,
      objects: [],
      frameResults: {},
      nextObjId: 1,
      currentObjId: null,
      error: null,
    }),

  clearSession: () =>
    set({
      sessionId: null,
      videoInfo: null,
      currentFrameIdx: 0,
      totalFrames: 0,
      objects: [],
      frameResults: {},
      nextObjId: 1,
      currentObjId: null,
      isPlaying: false,
    }),

  setLoading: (loading) => set({ isLoading: loading }),
  setError: (error) => set({ error }),

  setCurrentFrame: (frameIdx) => {
    const { totalFrames } = get();
    if (frameIdx >= 0 && frameIdx < totalFrames) {
      set({ currentFrameIdx: frameIdx });
    }
  },

  nextFrame: () => {
    const { currentFrameIdx, totalFrames } = get();
    if (currentFrameIdx < totalFrames - 1) {
      set({ currentFrameIdx: currentFrameIdx + 1 });
    }
  },

  prevFrame: () => {
    const { currentFrameIdx } = get();
    if (currentFrameIdx > 0) {
      set({ currentFrameIdx: currentFrameIdx - 1 });
    }
  },

  setPlaying: (playing) => set({ isPlaying: playing }),
  setPlaybackSpeed: (speed) => set({ playbackSpeed: speed }),

  addObject: (obj) =>
    set((state) => ({
      objects: [...state.objects.filter((o) => o.obj_id !== obj.obj_id), obj],
      nextObjId: Math.max(state.nextObjId, obj.obj_id + 1),
    })),

  removeObject: (objId) =>
    set((state) => ({
      objects: state.objects.filter((o) => o.obj_id !== objId),
      currentObjId: state.currentObjId === objId ? null : state.currentObjId,
    })),

  setCurrentObjId: (objId) => set({ currentObjId: objId }),

  updateObjectCategory: (objId, categoryName) =>
    set((state) => ({
      objects: state.objects.map((o) =>
        o.obj_id === objId ? { ...o, category_name: categoryName } : o
      ),
    })),

  setFrameResults: (frameIdx, results) =>
    set((state) => ({
      frameResults: { ...state.frameResults, [frameIdx]: results },
    })),

  setAllFrameResults: (results) => set({ frameResults: results }),

  setToolMode: (mode) => set({ toolMode: mode }),

  addPendingClick: (click) =>
    set((state) => ({
      pendingClicks: [...state.pendingClicks, click],
    })),

  clearPendingClicks: () => set({ pendingClicks: [] }),

  setCategories: (categories) => set({ categories }),

  addCategory: (category) =>
    set((state) => ({
      categories: [...state.categories, category],
    })),

  setExportStatus: (taskId, progress, status) =>
    set({
      exportTaskId: taskId,
      exportProgress: progress,
      exportStatus: status,
    }),
}));
