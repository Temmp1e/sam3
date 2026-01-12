import { useState, useEffect } from 'react';
import { useAnnotationStore } from '../stores/annotationStore';
import { startExport, getExportStatus } from '../services/api';
import { X, Download, CheckCircle, AlertCircle, Loader2 } from 'lucide-react';

interface ExportPanelProps {
  onClose: () => void;
}

export function ExportPanel({ onClose }: ExportPanelProps) {
  const [sampleFps, setSampleFps] = useState(1);
  const [outputDir, setOutputDir] = useState('/workspace/sam3/data/output_dataset');
  const [isExporting, setIsExporting] = useState(false);
  const [taskId, setTaskId] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState<'idle' | 'running' | 'completed' | 'failed'>('idle');
  const [message, setMessage] = useState('');
  const [outputPath, setOutputPath] = useState<string | null>(null);

  const { sessionId, videoInfo, categories, frameResults } = useAnnotationStore();

  // Poll for export status
  useEffect(() => {
    if (!taskId || status === 'completed' || status === 'failed') return;

    const pollInterval = setInterval(async () => {
      try {
        const response = await getExportStatus(taskId);
        setProgress(response.progress);
        setStatus(response.status as any);
        setMessage(response.message || '');
        if (response.output_path) {
          setOutputPath(response.output_path);
        }
      } catch (err) {
        console.error('Failed to get export status', err);
      }
    }, 1000);

    return () => clearInterval(pollInterval);
  }, [taskId, status]);

  const handleExport = async () => {
    if (!sessionId || !videoInfo) return;

    try {
      setIsExporting(true);
      setStatus('running');
      setProgress(0);

      const response = await startExport(sessionId, videoInfo.name, {
        sample_fps: sampleFps,
        output_dir: outputDir,
        categories,
      });

      setTaskId(response.task_id);
    } catch (err) {
      setStatus('failed');
      setMessage('Failed to start export');
      console.error(err);
    }
  };

  const annotatedFrameCount = Object.keys(frameResults).length;
  const estimatedImages = Math.ceil(
    (videoInfo?.total_frames || 0) / ((videoInfo?.fps || 30) / sampleFps)
  );

  return (
    <div className="fixed inset-0 bg-dark-950/80 flex items-center justify-center z-50">
      <div className="panel w-full max-w-lg mx-4 p-6">
        {/* Header */}
        <div className="flex items-center justify-between mb-6">
          <h2 className="text-lg font-semibold text-dark-100">Export COCO Dataset</h2>
          <button
            onClick={onClose}
            className="p-1 text-dark-400 hover:text-dark-100 transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {status === 'completed' ? (
          // Success state
          <div className="text-center py-8">
            <CheckCircle className="w-16 h-16 text-green-500 mx-auto mb-4" />
            <h3 className="text-lg font-medium text-dark-100 mb-2">Export Complete!</h3>
            <p className="text-dark-400 text-sm mb-4">{message}</p>
            {outputPath && (
              <div className="bg-dark-700 rounded-lg p-3 text-sm text-dark-300 font-mono break-all">
                {outputPath}
              </div>
            )}
            <button onClick={onClose} className="btn btn-primary mt-6">
              Done
            </button>
          </div>
        ) : status === 'failed' ? (
          // Error state
          <div className="text-center py-8">
            <AlertCircle className="w-16 h-16 text-red-500 mx-auto mb-4" />
            <h3 className="text-lg font-medium text-dark-100 mb-2">Export Failed</h3>
            <p className="text-red-400 text-sm">{message}</p>
            <button onClick={() => setStatus('idle')} className="btn btn-secondary mt-6">
              Try Again
            </button>
          </div>
        ) : status === 'running' ? (
          // Progress state
          <div className="py-8">
            <div className="flex items-center justify-center mb-6">
              <Loader2 className="w-12 h-12 text-primary-500 animate-spin" />
            </div>
            <div className="mb-4">
              <div className="flex justify-between text-sm mb-1">
                <span className="text-dark-400">Exporting...</span>
                <span className="text-dark-300">{Math.round(progress * 100)}%</span>
              </div>
              <div className="h-2 bg-dark-700 rounded-full overflow-hidden">
                <div
                  className="h-full bg-primary-500 transition-all duration-300"
                  style={{ width: `${progress * 100}%` }}
                />
              </div>
            </div>
            <p className="text-center text-dark-400 text-sm">{message}</p>
          </div>
        ) : (
          // Configuration state
          <>
            {/* Video info */}
            <div className="bg-dark-700/50 rounded-lg p-4 mb-6">
              <div className="grid grid-cols-2 gap-4 text-sm">
                <div>
                  <span className="text-dark-400">Video:</span>
                  <span className="text-dark-200 ml-2">{videoInfo?.name}</span>
                </div>
                <div>
                  <span className="text-dark-400">Total frames:</span>
                  <span className="text-dark-200 ml-2">{videoInfo?.total_frames}</span>
                </div>
                <div>
                  <span className="text-dark-400">Annotated frames:</span>
                  <span className="text-primary-400 ml-2">{annotatedFrameCount}</span>
                </div>
                <div>
                  <span className="text-dark-400">Categories:</span>
                  <span className="text-dark-200 ml-2">{categories.length}</span>
                </div>
              </div>
            </div>

            {/* Settings */}
            <div className="space-y-4 mb-6">
              <div>
                <label className="block text-sm text-dark-300 mb-1">
                  Sample Rate (frames per second)
                </label>
                <input
                  type="number"
                  value={sampleFps}
                  onChange={(e) => setSampleFps(parseFloat(e.target.value) || 1)}
                  min={0.1}
                  max={videoInfo?.fps || 30}
                  step={0.1}
                  className="input"
                />
                <p className="text-xs text-dark-400 mt-1">
                  Estimated output: ~{estimatedImages} images
                </p>
              </div>

              <div>
                <label className="block text-sm text-dark-300 mb-1">Output Directory</label>
                <input
                  type="text"
                  value={outputDir}
                  onChange={(e) => setOutputDir(e.target.value)}
                  className="input font-mono text-sm"
                />
              </div>
            </div>

            {/* Categories preview */}
            <div className="mb-6">
              <label className="block text-sm text-dark-300 mb-2">Categories</label>
              <div className="flex flex-wrap gap-2">
                {categories.map((cat) => (
                  <span
                    key={cat.id}
                    className="px-2 py-1 bg-dark-700 rounded text-sm text-dark-300"
                  >
                    {cat.id}: {cat.name}
                  </span>
                ))}
              </div>
            </div>

            {/* Warning if no annotations */}
            {annotatedFrameCount === 0 && (
              <div className="bg-yellow-500/10 border border-yellow-500/30 rounded-lg p-3 mb-6 text-sm text-yellow-400">
                ⚠️ No annotations found. Please propagate annotations before exporting.
              </div>
            )}

            {/* Export button */}
            <div className="flex gap-3">
              <button onClick={onClose} className="flex-1 btn btn-secondary">
                Cancel
              </button>
              <button
                onClick={handleExport}
                disabled={annotatedFrameCount === 0}
                className="flex-1 btn btn-primary flex items-center justify-center gap-2"
              >
                <Download className="w-4 h-4" />
                Export
              </button>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
