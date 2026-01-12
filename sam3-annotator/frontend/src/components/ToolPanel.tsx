import { useState } from 'react';
import { useAnnotationStore } from '../stores/annotationStore';
import {
  addTextPrompt,
  propagate,
  resetSession,
  closeSession,
} from '../services/api';
import {
  MousePointer2,
  CirclePlus,
  CircleMinus,
  Type,
  RefreshCw,
  ArrowRight,
  ArrowLeft,
  Layers,
  LogOut,
  Loader2,
} from 'lucide-react';

export function ToolPanel() {
  const [textPrompt, setTextPrompt] = useState('');
  const [isPropagating, setIsPropagating] = useState(false);

  const {
    sessionId,
    videoInfo,
    toolMode,
    currentFrameIdx,
    categories,
    setToolMode,
    setLoading,
    setError,
    setFrameResults,
    setAllFrameResults,
    addObject,
    clearSession,
  } = useAnnotationStore();

  const handleTextPrompt = async () => {
    if (!sessionId || !textPrompt.trim()) return;

    try {
      setLoading(true);
      const response = await addTextPrompt(sessionId, {
        frame_idx: currentFrameIdx,
        text: textPrompt.trim(),
        category_name: textPrompt.trim(),
      });

      setFrameResults(currentFrameIdx, response.objects);

      // Add all detected objects
      for (const obj of response.objects) {
        addObject({
          obj_id: obj.obj_id,
          category_name: obj.category_name,
          color: obj.color,
        });
      }

      setTextPrompt('');
    } catch (err) {
      setError('Failed to add text prompt');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handlePropagate = async (direction: 'forward' | 'backward' | 'both') => {
    if (!sessionId) return;

    try {
      setIsPropagating(true);
      setLoading(true);

      const response = await propagate(sessionId, {
        start_frame_idx: currentFrameIdx,
        direction,
      });

      // Convert string keys to numbers and update all frame results
      const results: Record<number, any[]> = {};
      for (const [frameStr, objs] of Object.entries(response.frames)) {
        results[parseInt(frameStr, 10)] = objs;
      }
      setAllFrameResults(results);
    } catch (err) {
      setError('Failed to propagate');
      console.error(err);
    } finally {
      setIsPropagating(false);
      setLoading(false);
    }
  };

  const handleReset = async () => {
    if (!sessionId) return;

    if (!confirm('Reset all annotations? This cannot be undone.')) return;

    try {
      setLoading(true);
      await resetSession(sessionId);
      setAllFrameResults({});
    } catch (err) {
      setError('Failed to reset session');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleCloseSession = async () => {
    if (!sessionId) return;

    if (!confirm('Close this session and return to video selection?')) return;

    try {
      setLoading(true);
      await closeSession(sessionId);
      clearSession();
    } catch (err) {
      setError('Failed to close session');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-4 border-b border-dark-700">
      {/* Tool mode buttons */}
      <div className="mb-4">
        <h3 className="text-xs font-medium text-dark-400 uppercase mb-2">Click Mode</h3>
        <div className="flex gap-1">
          <button
            onClick={() => setToolMode('select')}
            className={`flex-1 p-2 rounded-lg flex items-center justify-center gap-2 transition-colors ${
              toolMode === 'select'
                ? 'bg-dark-600 text-dark-100'
                : 'text-dark-400 hover:bg-dark-700'
            }`}
            title="Select mode"
          >
            <MousePointer2 className="w-4 h-4" />
          </button>
          <button
            onClick={() => setToolMode('positive')}
            className={`flex-1 p-2 rounded-lg flex items-center justify-center gap-2 transition-colors ${
              toolMode === 'positive'
                ? 'bg-green-500/20 text-green-400 border border-green-500/50'
                : 'text-dark-400 hover:bg-dark-700'
            }`}
            title="Positive click (add to mask)"
          >
            <CirclePlus className="w-4 h-4" />
          </button>
          <button
            onClick={() => setToolMode('negative')}
            className={`flex-1 p-2 rounded-lg flex items-center justify-center gap-2 transition-colors ${
              toolMode === 'negative'
                ? 'bg-red-500/20 text-red-400 border border-red-500/50'
                : 'text-dark-400 hover:bg-dark-700'
            }`}
            title="Negative click (remove from mask)"
          >
            <CircleMinus className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Text prompt */}
      <div className="mb-4">
        <h3 className="text-xs font-medium text-dark-400 uppercase mb-2">Text Prompt</h3>
        <div className="flex gap-2">
          <input
            type="text"
            value={textPrompt}
            onChange={(e) => setTextPrompt(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleTextPrompt()}
            placeholder="e.g., curb, road..."
            className="input flex-1 text-sm"
          />
          <button
            onClick={handleTextPrompt}
            disabled={!textPrompt.trim()}
            className="btn btn-primary p-2"
            title="Detect with text"
          >
            <Type className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Propagation */}
      <div className="mb-4">
        <h3 className="text-xs font-medium text-dark-400 uppercase mb-2">Propagate</h3>
        <div className="flex gap-1">
          <button
            onClick={() => handlePropagate('backward')}
            disabled={isPropagating}
            className="flex-1 btn btn-secondary text-sm flex items-center justify-center gap-1"
            title="Propagate to previous frames"
          >
            <ArrowLeft className="w-4 h-4" />
            Back
          </button>
          <button
            onClick={() => handlePropagate('both')}
            disabled={isPropagating}
            className="flex-1 btn btn-primary text-sm flex items-center justify-center gap-1"
            title="Propagate to all frames"
          >
            {isPropagating ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Layers className="w-4 h-4" />
            )}
            All
          </button>
          <button
            onClick={() => handlePropagate('forward')}
            disabled={isPropagating}
            className="flex-1 btn btn-secondary text-sm flex items-center justify-center gap-1"
            title="Propagate to next frames"
          >
            Fwd
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      </div>

      {/* Session controls */}
      <div className="flex gap-2">
        <button
          onClick={handleReset}
          className="flex-1 btn btn-secondary text-sm flex items-center justify-center gap-1"
          title="Reset all annotations"
        >
          <RefreshCw className="w-4 h-4" />
          Reset
        </button>
        <button
          onClick={handleCloseSession}
          className="flex-1 btn btn-danger text-sm flex items-center justify-center gap-1"
          title="Close session"
        >
          <LogOut className="w-4 h-4" />
          Close
        </button>
      </div>
    </div>
  );
}
