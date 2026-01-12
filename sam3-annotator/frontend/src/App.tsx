import { useState, useEffect } from 'react';
import { useAnnotationStore } from './stores/annotationStore';
import { VideoSelector } from './components/VideoSelector';
import { AnnotationCanvas } from './components/AnnotationCanvas';
import { PlaybackControls } from './components/PlaybackControls';
import { ToolPanel } from './components/ToolPanel';
import { ObjectList } from './components/ObjectList';
import { ExportPanel } from './components/ExportPanel';
import { Loader2 } from 'lucide-react';

function App() {
  const { sessionId, videoInfo, isLoading, error, setError } = useAnnotationStore();
  const [showExport, setShowExport] = useState(false);

  // Clear error after 5 seconds
  useEffect(() => {
    if (error) {
      const timer = setTimeout(() => setError(null), 5000);
      return () => clearTimeout(timer);
    }
  }, [error, setError]);

  return (
    <div className="h-screen w-screen flex flex-col bg-dark-950 overflow-hidden">
      {/* Header */}
      <header className="h-14 flex items-center justify-between px-6 bg-dark-900 border-b border-dark-700">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-primary-400 to-primary-600 flex items-center justify-center">
            <span className="text-white font-bold text-sm">S3</span>
          </div>
          <h1 className="text-lg font-semibold text-dark-100">SAM3 Annotator</h1>
        </div>

        {videoInfo && (
          <div className="flex items-center gap-4 text-sm text-dark-400">
            <span>{videoInfo.name}</span>
            <span>|</span>
            <span>{videoInfo.width}×{videoInfo.height}</span>
            <span>|</span>
            <span>{videoInfo.fps.toFixed(1)} fps</span>
            <span>|</span>
            <span>{videoInfo.total_frames} frames</span>
          </div>
        )}

        <div className="flex items-center gap-2">
          {sessionId && (
            <button
              onClick={() => setShowExport(true)}
              className="btn btn-primary text-sm"
            >
              Export COCO
            </button>
          )}
        </div>
      </header>

      {/* Error banner */}
      {error && (
        <div className="bg-red-500/20 border-b border-red-500/50 px-6 py-2 text-red-400 text-sm animate-slide-up">
          {error}
        </div>
      )}

      {/* Loading overlay */}
      {isLoading && (
        <div className="absolute inset-0 bg-dark-950/80 z-50 flex items-center justify-center">
          <div className="flex flex-col items-center gap-4">
            <Loader2 className="w-12 h-12 text-primary-500 animate-spin" />
            <span className="text-dark-300">Processing...</span>
          </div>
        </div>
      )}

      {/* Main content */}
      <main className="flex-1 flex overflow-hidden">
        {!sessionId ? (
          // Video selector when no session
          <VideoSelector />
        ) : (
          // Annotation workspace
          <>
            {/* Left panel - Tools */}
            <aside className="w-72 bg-dark-900 border-r border-dark-700 flex flex-col">
              <ToolPanel />
              <div className="flex-1 overflow-hidden">
                <ObjectList />
              </div>
            </aside>

            {/* Center - Canvas */}
            <div className="flex-1 flex flex-col">
              <div className="flex-1 relative overflow-hidden">
                <AnnotationCanvas />
              </div>
              <PlaybackControls />
            </div>
          </>
        )}
      </main>

      {/* Export modal */}
      {showExport && (
        <ExportPanel onClose={() => setShowExport(false)} />
      )}
    </div>
  );
}

export default App;
