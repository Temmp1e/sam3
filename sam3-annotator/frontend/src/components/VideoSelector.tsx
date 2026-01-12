import { useState, useEffect } from 'react';
import { useAnnotationStore } from '../stores/annotationStore';
import { getVideoList, startSession } from '../services/api';
import type { VideoInfo } from '../types';
import { Video, Clock, Maximize, Play, Loader2 } from 'lucide-react';

export function VideoSelector() {
  const [videos, setVideos] = useState<VideoInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedVideo, setSelectedVideo] = useState<string | null>(null);
  const { setSession, setLoading: setGlobalLoading, setError } = useAnnotationStore();

  useEffect(() => {
    loadVideos();
  }, []);

  const loadVideos = async () => {
    try {
      setLoading(true);
      const videoList = await getVideoList();
      setVideos(videoList);
    } catch (err) {
      setError('Failed to load video list');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleStartSession = async (videoName: string) => {
    try {
      setGlobalLoading(true);
      setSelectedVideo(videoName);
      const response = await startSession({ video_name: videoName });
      setSession(response.session_id, response.video_info);
    } catch (err) {
      setError('Failed to start session');
      console.error(err);
    } finally {
      setGlobalLoading(false);
      setSelectedVideo(null);
    }
  };

  const formatDuration = (seconds: number): string => {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  if (loading) {
    return (
      <div className="flex-1 flex items-center justify-center">
        <Loader2 className="w-8 h-8 text-primary-500 animate-spin" />
      </div>
    );
  }

  return (
    <div className="flex-1 flex flex-col items-center justify-center p-8">
      <div className="max-w-4xl w-full">
        <div className="text-center mb-8">
          <h2 className="text-2xl font-bold text-dark-100 mb-2">Select a Video</h2>
          <p className="text-dark-400">Choose a video from the server to start annotating</p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {videos.map((video) => (
            <button
              key={video.name}
              onClick={() => handleStartSession(video.name)}
              disabled={selectedVideo !== null}
              className={`
                panel p-4 text-left transition-all duration-200
                hover:border-primary-500/50 hover:bg-dark-700/50
                disabled:opacity-50 disabled:cursor-not-allowed
                ${selectedVideo === video.name ? 'border-primary-500 bg-primary-500/10' : ''}
              `}
            >
              <div className="flex items-start gap-3">
                <div className="w-10 h-10 rounded-lg bg-dark-700 flex items-center justify-center flex-shrink-0">
                  {selectedVideo === video.name ? (
                    <Loader2 className="w-5 h-5 text-primary-500 animate-spin" />
                  ) : (
                    <Video className="w-5 h-5 text-primary-400" />
                  )}
                </div>
                <div className="flex-1 min-w-0">
                  <h3 className="font-medium text-dark-100 truncate">{video.name}</h3>
                  <div className="flex flex-wrap gap-x-3 gap-y-1 mt-2 text-xs text-dark-400">
                    <span className="flex items-center gap-1">
                      <Maximize className="w-3 h-3" />
                      {video.width}×{video.height}
                    </span>
                    <span className="flex items-center gap-1">
                      <Play className="w-3 h-3" />
                      {video.fps.toFixed(1)} fps
                    </span>
                    <span className="flex items-center gap-1">
                      <Clock className="w-3 h-3" />
                      {formatDuration(video.duration_seconds)}
                    </span>
                  </div>
                </div>
              </div>
            </button>
          ))}
        </div>

        {videos.length === 0 && (
          <div className="text-center py-12 text-dark-400">
            <Video className="w-12 h-12 mx-auto mb-4 opacity-50" />
            <p>No videos found in the configured directories</p>
          </div>
        )}
      </div>
    </div>
  );
}
