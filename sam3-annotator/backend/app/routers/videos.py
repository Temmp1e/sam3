# Copyright (c) 2026. All Rights Reserved.
"""Video management API routes."""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from app.models.schemas import VideoInfo, VideoListResponse
from app.services.frame_service import (
    extract_frame,
    find_video_path,
    frame_to_jpeg_bytes,
    get_video_info,
    list_videos,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/videos", tags=["videos"])


@router.get("", response_model=VideoListResponse)
async def get_video_list():
    """Get list of all available videos.

    Returns:
        VideoListResponse with list of videos.
    """
    try:
        videos = list_videos()
        return VideoListResponse(videos=videos)
    except Exception as e:
        logger.error(f"Error listing videos: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{video_name}/info", response_model=VideoInfo)
async def get_video_metadata(video_name: str):
    """Get metadata for a specific video.

    Args:
        video_name: Video filename.

    Returns:
        VideoInfo object.
    """
    video_path = find_video_path(video_name)
    if not video_path:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_name}")

    try:
        return get_video_info(video_path)
    except Exception as e:
        logger.error(f"Error getting video info for {video_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{video_name}/frame/{frame_idx}")
async def get_video_frame(video_name: str, frame_idx: int, quality: int = 85):
    """Get a specific frame from video as JPEG.

    Args:
        video_name: Video filename.
        frame_idx: Frame index.
        quality: JPEG quality (0-100).

    Returns:
        JPEG image response.
    """
    video_path = find_video_path(video_name)
    if not video_path:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_name}")

    try:
        # Get video info to validate frame index
        info = get_video_info(video_path)
        if frame_idx < 0 or frame_idx >= info.total_frames:
            raise HTTPException(
                status_code=400,
                detail=f"Frame index {frame_idx} out of range (0-{info.total_frames - 1})",
            )

        frame = extract_frame(video_path, frame_idx)
        jpeg_bytes = frame_to_jpeg_bytes(frame, quality)

        return Response(
            content=jpeg_bytes,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "max-age=3600",
                "X-Frame-Index": str(frame_idx),
                "X-Total-Frames": str(info.total_frames),
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error extracting frame {frame_idx} from {video_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
