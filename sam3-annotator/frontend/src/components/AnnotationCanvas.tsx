import { useRef, useState, useEffect, useCallback } from 'react';
import { useAnnotationStore } from '../stores/annotationStore';
import { getFrameUrl, addClickPrompt, addTextPrompt, propagate } from '../services/api';
import type { FrameObjectResult } from '../types';
import { Loader2 } from 'lucide-react';

export function AnnotationCanvas() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const [isImageLoading, setIsImageLoading] = useState(true);
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });

  const {
    sessionId,
    videoInfo,
    currentFrameIdx,
    frameResults,
    toolMode,
    currentObjId,
    nextObjId,
    categories,
    setLoading,
    setError,
    setFrameResults,
    addObject,
    setCurrentObjId,
  } = useAnnotationStore();

  // Load frame image
  useEffect(() => {
    if (!videoInfo) return;

    setIsImageLoading(true);
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = getFrameUrl(videoInfo.name, currentFrameIdx);

    img.onload = () => {
      imageRef.current = img;
      setIsImageLoading(false);
      fitToContainer();
      drawCanvas();
    };

    img.onerror = () => {
      setIsImageLoading(false);
      setError('Failed to load frame');
    };
  }, [videoInfo, currentFrameIdx]);

  // Redraw when results change
  useEffect(() => {
    if (imageRef.current) {
      drawCanvas();
    }
  }, [frameResults, currentFrameIdx, currentObjId]);

  // Resize handler
  useEffect(() => {
    const handleResize = () => {
      fitToContainer();
      drawCanvas();
    };
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  const fitToContainer = useCallback(() => {
    if (!containerRef.current || !imageRef.current || !canvasRef.current) return;

    const container = containerRef.current;
    const img = imageRef.current;
    const canvas = canvasRef.current;

    const containerWidth = container.clientWidth;
    const containerHeight = container.clientHeight;

    const scaleX = containerWidth / img.width;
    const scaleY = containerHeight / img.height;
    const newScale = Math.min(scaleX, scaleY, 1) * 0.95;

    canvas.width = containerWidth;
    canvas.height = containerHeight;

    const offsetX = (containerWidth - img.width * newScale) / 2;
    const offsetY = (containerHeight - img.height * newScale) / 2;

    setScale(newScale);
    setOffset({ x: offsetX, y: offsetY });
  }, []);

  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    const img = imageRef.current;

    if (!canvas || !ctx || !img) return;

    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw image
    ctx.drawImage(img, offset.x, offset.y, img.width * scale, img.height * scale);

    // Draw masks
    const results = frameResults[currentFrameIdx] || [];
    for (const obj of results) {
      drawMask(ctx, obj, obj.obj_id === currentObjId);
    }
  }, [frameResults, currentFrameIdx, currentObjId, scale, offset]);

  const drawMask = (ctx: CanvasRenderingContext2D, obj: FrameObjectResult, isSelected: boolean) => {
    const { mask_rle, color, bbox, category_name, obj_id } = obj;

    // Decode RLE mask (simplified - in production use proper RLE decoding)
    // For now, just draw bbox
    const [x, y, w, h] = bbox;

    // Parse color
    const r = parseInt(color.slice(1, 3), 16);
    const g = parseInt(color.slice(3, 5), 16);
    const b = parseInt(color.slice(5, 7), 16);

    // Draw semi-transparent rectangle (as mask placeholder)
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, 0.3)`;
    ctx.fillRect(
      offset.x + x * scale,
      offset.y + y * scale,
      w * scale,
      h * scale
    );

    // Draw bbox border
    ctx.strokeStyle = color;
    ctx.lineWidth = isSelected ? 3 : 2;
    ctx.strokeRect(
      offset.x + x * scale,
      offset.y + y * scale,
      w * scale,
      h * scale
    );

    // Draw label
    const label = `${category_name} (${obj_id})`;
    ctx.font = '12px JetBrains Mono';
    const textMetrics = ctx.measureText(label);
    const textHeight = 16;

    // Label background
    ctx.fillStyle = color;
    ctx.fillRect(
      offset.x + x * scale,
      offset.y + y * scale - textHeight - 2,
      textMetrics.width + 8,
      textHeight
    );

    // Label text
    ctx.fillStyle = '#000000';
    ctx.fillText(
      label,
      offset.x + x * scale + 4,
      offset.y + y * scale - 5
    );
  };

  const getImageCoordinates = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!canvasRef.current || !imageRef.current) return null;

    const rect = canvasRef.current.getBoundingClientRect();
    const canvasX = e.clientX - rect.left;
    const canvasY = e.clientY - rect.top;

    // Convert to image coordinates
    const imgX = (canvasX - offset.x) / scale;
    const imgY = (canvasY - offset.y) / scale;

    // Check if within image bounds
    if (imgX < 0 || imgX > imageRef.current.width || imgY < 0 || imgY > imageRef.current.height) {
      return null;
    }

    // Convert to relative coordinates (0-1)
    const relX = imgX / imageRef.current.width;
    const relY = imgY / imageRef.current.height;

    return { x: relX, y: relY };
  };

  const handleCanvasClick = async (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!sessionId || toolMode === 'select') return;

    const coords = getImageCoordinates(e);
    if (!coords) return;

    const isPositive = toolMode === 'positive';
    const objId = currentObjId ?? nextObjId;
    const categoryName = categories[0]?.name || 'object';

    try {
      setLoading(true);

      const response = await addClickPrompt(sessionId, {
        frame_idx: currentFrameIdx,
        obj_id: objId,
        x: coords.x,
        y: coords.y,
        is_positive: isPositive,
        category_name: categoryName,
      });

      // Update results
      setFrameResults(currentFrameIdx, response.objects);

      // Add object if new
      const newObj = response.objects.find((o) => o.obj_id === objId);
      if (newObj) {
        addObject({
          obj_id: newObj.obj_id,
          category_name: newObj.category_name,
          color: newObj.color,
        });
        setCurrentObjId(newObj.obj_id);
      }
    } catch (err) {
      setError('Failed to add click prompt');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const getCursor = () => {
    if (toolMode === 'select') return 'default';
    return 'crosshair';
  };

  return (
    <div
      ref={containerRef}
      className="w-full h-full bg-dark-950 relative overflow-hidden"
    >
      {isImageLoading && (
        <div className="absolute inset-0 flex items-center justify-center">
          <Loader2 className="w-8 h-8 text-primary-500 animate-spin" />
        </div>
      )}

      <canvas
        ref={canvasRef}
        onClick={handleCanvasClick}
        className={`w-full h-full ${isImageLoading ? 'opacity-0' : 'opacity-100'}`}
        style={{ cursor: getCursor() }}
      />

      {/* Frame info overlay */}
      <div className="absolute bottom-4 left-4 panel px-3 py-1.5 text-xs text-dark-300">
        Frame {currentFrameIdx + 1} / {videoInfo?.total_frames || 0}
        {frameResults[currentFrameIdx] && (
          <span className="ml-2 text-primary-400">
            • {frameResults[currentFrameIdx].length} objects
          </span>
        )}
      </div>

      {/* Tool indicator */}
      <div className="absolute top-4 right-4 panel px-3 py-1.5 text-xs">
        <span className={`
          ${toolMode === 'positive' ? 'text-green-400' : ''}
          ${toolMode === 'negative' ? 'text-red-400' : ''}
          ${toolMode === 'select' ? 'text-dark-300' : ''}
        `}>
          {toolMode === 'positive' && '● Positive Click'}
          {toolMode === 'negative' && '● Negative Click'}
          {toolMode === 'select' && '○ Select Mode'}
        </span>
      </div>
    </div>
  );
}
