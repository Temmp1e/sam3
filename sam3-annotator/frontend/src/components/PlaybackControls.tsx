import { useEffect, useRef } from 'react';
import { useAnnotationStore } from '../stores/annotationStore';
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  ChevronsLeft,
  ChevronsRight,
} from 'lucide-react';

export function PlaybackControls() {
  const {
    currentFrameIdx,
    totalFrames,
    isPlaying,
    playbackSpeed,
    videoInfo,
    frameResults,
    setCurrentFrame,
    nextFrame,
    prevFrame,
    setPlaying,
    setPlaybackSpeed,
  } = useAnnotationStore();

  const playbackRef = useRef<number | null>(null);

  // Playback loop
  useEffect(() => {
    if (isPlaying && videoInfo) {
      const interval = 1000 / (videoInfo.fps * playbackSpeed);
      playbackRef.current = window.setInterval(() => {
        if (currentFrameIdx >= totalFrames - 1) {
          setPlaying(false);
        } else {
          nextFrame();
        }
      }, interval);
    }

    return () => {
      if (playbackRef.current) {
        clearInterval(playbackRef.current);
      }
    };
  }, [isPlaying, playbackSpeed, currentFrameIdx, totalFrames, videoInfo]);

  // Keyboard shortcuts
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) {
        return;
      }

      switch (e.key) {
        case ' ':
          e.preventDefault();
          setPlaying(!isPlaying);
          break;
        case 'ArrowLeft':
        case 'a':
          e.preventDefault();
          prevFrame();
          break;
        case 'ArrowRight':
        case 'd':
          e.preventDefault();
          nextFrame();
          break;
        case 'Home':
          e.preventDefault();
          setCurrentFrame(0);
          break;
        case 'End':
          e.preventDefault();
          setCurrentFrame(totalFrames - 1);
          break;
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isPlaying, totalFrames]);

  const handleSliderChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setCurrentFrame(parseInt(e.target.value, 10));
  };

  const formatTime = (frameIdx: number): string => {
    if (!videoInfo) return '0:00';
    const seconds = frameIdx / videoInfo.fps;
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  // Calculate progress bar segments with annotations
  const getProgressSegments = () => {
    const segments: { start: number; end: number; hasAnnotation: boolean }[] = [];
    let currentStart = 0;
    let currentHasAnnotation = Boolean(frameResults[0]?.length);

    for (let i = 1; i < totalFrames; i++) {
      const hasAnnotation = Boolean(frameResults[i]?.length);
      if (hasAnnotation !== currentHasAnnotation) {
        segments.push({
          start: currentStart,
          end: i - 1,
          hasAnnotation: currentHasAnnotation,
        });
        currentStart = i;
        currentHasAnnotation = hasAnnotation;
      }
    }
    segments.push({
      start: currentStart,
      end: totalFrames - 1,
      hasAnnotation: currentHasAnnotation,
    });

    return segments;
  };

  return (
    <div className="h-20 bg-dark-900 border-t border-dark-700 px-6 py-3 flex flex-col gap-2">
      {/* Progress bar */}
      <div className="relative h-2 group">
        {/* Background track */}
        <div className="absolute inset-0 bg-dark-700 rounded-full overflow-hidden">
          {/* Annotation segments */}
          {getProgressSegments().map((segment, idx) => (
            <div
              key={idx}
              className={`absolute h-full ${segment.hasAnnotation ? 'bg-primary-500/40' : ''}`}
              style={{
                left: `${(segment.start / totalFrames) * 100}%`,
                width: `${((segment.end - segment.start + 1) / totalFrames) * 100}%`,
              }}
            />
          ))}
        </div>

        {/* Progress fill */}
        <div
          className="absolute h-full bg-primary-500 rounded-full"
          style={{ width: `${(currentFrameIdx / totalFrames) * 100}%` }}
        />

        {/* Slider */}
        <input
          type="range"
          min={0}
          max={totalFrames - 1}
          value={currentFrameIdx}
          onChange={handleSliderChange}
          className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
        />

        {/* Thumb indicator */}
        <div
          className="absolute top-1/2 -translate-y-1/2 w-3 h-3 bg-white rounded-full shadow-lg transition-transform group-hover:scale-125"
          style={{ left: `calc(${(currentFrameIdx / totalFrames) * 100}% - 6px)` }}
        />
      </div>

      {/* Controls */}
      <div className="flex items-center justify-between">
        {/* Time display */}
        <div className="text-sm text-dark-400 w-32">
          {formatTime(currentFrameIdx)} / {formatTime(totalFrames - 1)}
        </div>

        {/* Playback buttons */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => setCurrentFrame(0)}
            className="p-2 text-dark-400 hover:text-dark-100 transition-colors"
            title="Go to start (Home)"
          >
            <ChevronsLeft className="w-5 h-5" />
          </button>

          <button
            onClick={prevFrame}
            className="p-2 text-dark-400 hover:text-dark-100 transition-colors"
            title="Previous frame (←)"
          >
            <SkipBack className="w-5 h-5" />
          </button>

          <button
            onClick={() => setPlaying(!isPlaying)}
            className="p-3 bg-primary-500 hover:bg-primary-600 text-white rounded-full transition-colors"
            title="Play/Pause (Space)"
          >
            {isPlaying ? (
              <Pause className="w-5 h-5" />
            ) : (
              <Play className="w-5 h-5 ml-0.5" />
            )}
          </button>

          <button
            onClick={nextFrame}
            className="p-2 text-dark-400 hover:text-dark-100 transition-colors"
            title="Next frame (→)"
          >
            <SkipForward className="w-5 h-5" />
          </button>

          <button
            onClick={() => setCurrentFrame(totalFrames - 1)}
            className="p-2 text-dark-400 hover:text-dark-100 transition-colors"
            title="Go to end (End)"
          >
            <ChevronsRight className="w-5 h-5" />
          </button>
        </div>

        {/* Speed control */}
        <div className="flex items-center gap-2 w-32 justify-end">
          <span className="text-sm text-dark-400">Speed:</span>
          <select
            value={playbackSpeed}
            onChange={(e) => setPlaybackSpeed(parseFloat(e.target.value))}
            className="bg-dark-700 border border-dark-600 rounded px-2 py-1 text-sm text-dark-200"
          >
            <option value={0.25}>0.25x</option>
            <option value={0.5}>0.5x</option>
            <option value={1}>1x</option>
            <option value={2}>2x</option>
            <option value={4}>4x</option>
          </select>
        </div>
      </div>
    </div>
  );
}
