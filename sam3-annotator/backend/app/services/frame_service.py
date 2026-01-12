# Copyright (c) 2026. All Rights Reserved.
"""Frame extraction and rendering service."""

import io
import logging
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.config import VIDEO_DIRS, get_color_for_obj_id
from app.models.schemas import FrameObjectResult, VideoInfo

logger = logging.getLogger(__name__)


def find_video_path(video_name: str) -> Optional[str]:
    """Find the full path for a video by name.

    Args:
        video_name: Video filename.

    Returns:
        Full path to the video or None if not found.
    """
    for video_dir in VIDEO_DIRS:
        video_path = os.path.join(video_dir, video_name)
        if os.path.exists(video_path):
            return video_path
    return None


def list_videos() -> List[VideoInfo]:
    """List all available videos.

    Returns:
        List of VideoInfo objects.
    """
    videos = []
    seen_names = set()

    for video_dir in VIDEO_DIRS:
        if not os.path.exists(video_dir):
            continue

        for filename in os.listdir(video_dir):
            if filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                if filename in seen_names:
                    continue
                seen_names.add(filename)

                video_path = os.path.join(video_dir, filename)
                try:
                    info = get_video_info(video_path)
                    videos.append(info)
                except Exception as e:
                    logger.warning(f"Could not read video {video_path}: {e}")

    return videos


def get_video_info(video_path: str) -> VideoInfo:
    """Get video metadata.

    Args:
        video_path: Path to video file.

    Returns:
        VideoInfo object.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration_seconds = total_frames / fps if fps > 0 else 0

    return VideoInfo(
        name=os.path.basename(video_path),
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_seconds=duration_seconds,
    )


def extract_frame(video_path: str, frame_idx: int) -> np.ndarray:
    """Extract a single frame from video.

    Args:
        video_path: Path to video file.
        frame_idx: Frame index to extract.

    Returns:
        Frame as numpy array (RGB).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise ValueError(f"Could not read frame {frame_idx} from {video_path}")

    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame_rgb


def frame_to_jpeg_bytes(frame: np.ndarray, quality: int = 85) -> bytes:
    """Convert frame to JPEG bytes.

    Args:
        frame: Frame as numpy array (RGB).
        quality: JPEG quality (0-100).

    Returns:
        JPEG bytes.
    """
    img = Image.fromarray(frame)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def render_frame_with_masks(
    frame: np.ndarray,
    objects: List[FrameObjectResult],
    alpha: float = 0.5,
    show_bbox: bool = True,
    show_label: bool = True,
) -> np.ndarray:
    """Render frame with mask overlays.

    Args:
        frame: Original frame (RGB).
        objects: List of object results with masks.
        alpha: Mask transparency (0-1).
        show_bbox: Whether to draw bounding boxes.
        show_label: Whether to draw labels.

    Returns:
        Frame with masks overlaid (RGB).
    """
    from pycocotools import mask as mask_utils

    result = frame.copy()
    height, width = frame.shape[:2]

    for obj in objects:
        # Decode mask
        rle = {
            "size": obj.mask_rle["size"],
            "counts": obj.mask_rle["counts"].encode("utf-8"),
        }
        mask = mask_utils.decode(rle)

        # Resize mask if needed
        if mask.shape[0] != height or mask.shape[1] != width:
            mask = cv2.resize(
                mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
            )

        # Parse color
        color_hex = obj.color.lstrip("#")
        color_rgb = tuple(int(color_hex[i : i + 2], 16) for i in (0, 2, 4))

        # Apply mask overlay
        mask_bool = mask > 0
        for c in range(3):
            result[:, :, c] = np.where(
                mask_bool,
                result[:, :, c] * (1 - alpha) + color_rgb[c] * alpha,
                result[:, :, c],
            )

        # Draw bounding box
        if show_bbox:
            x, y, w, h = [int(v) for v in obj.bbox]
            cv2.rectangle(result, (x, y), (x + w, y + h), color_rgb, 2)

        # Draw label
        if show_label:
            x, y, _, _ = [int(v) for v in obj.bbox]
            label = f"{obj.category_name} ({obj.obj_id})"

            # Background for text
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                result, (x, y - text_h - 4), (x + text_w, y), color_rgb, -1
            )

            # Text (black for contrast)
            cv2.putText(
                result,
                label,
                (x, y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )

    return result


def save_frame_as_image(
    frame: np.ndarray, output_path: str, quality: int = 95
) -> None:
    """Save frame as image file.

    Args:
        frame: Frame as numpy array (RGB).
        output_path: Output file path.
        quality: JPEG quality.
    """
    img = Image.fromarray(frame)
    img.save(output_path, quality=quality)
