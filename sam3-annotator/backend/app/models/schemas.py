# Copyright (c) 2026. All Rights Reserved.
"""Pydantic models for API request/response schemas."""

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# ============== Video Models ==============
class VideoInfo(BaseModel):
    """Video metadata information."""

    name: str
    path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float


class VideoListResponse(BaseModel):
    """Response for video list endpoint."""

    videos: List[VideoInfo]


# ============== Session Models ==============
class StartSessionRequest(BaseModel):
    """Request to start a new annotation session."""

    video_name: str


class StartSessionResponse(BaseModel):
    """Response after starting a session."""

    session_id: str
    video_info: VideoInfo


# ============== Prompt Models ==============
class TextPromptRequest(BaseModel):
    """Request to add a text prompt."""

    frame_idx: int
    text: str
    category_name: Optional[str] = None


class ClickPromptRequest(BaseModel):
    """Request to add a click prompt."""

    frame_idx: int
    obj_id: int
    x: float = Field(..., ge=0.0, le=1.0, description="Relative x coordinate")
    y: float = Field(..., ge=0.0, le=1.0, description="Relative y coordinate")
    is_positive: bool = True
    category_name: Optional[str] = None


class MultiClickPromptRequest(BaseModel):
    """Request to add multiple clicks at once."""

    frame_idx: int
    obj_id: int
    points: List[List[float]]  # [[x1, y1], [x2, y2], ...]
    labels: List[int]  # [1, 0, 1, ...]  1=positive, 0=negative
    category_name: Optional[str] = None


class PropagateRequest(BaseModel):
    """Request to propagate annotations."""

    start_frame_idx: int
    direction: Literal["forward", "backward", "both"] = "forward"
    max_frames: Optional[int] = None


# ============== Object Models ==============
class ObjectInfo(BaseModel):
    """Information about a tracked object."""

    obj_id: int
    category_name: str
    color: str
    bbox: Optional[List[float]] = None  # [x, y, w, h]
    area: Optional[int] = None
    score: Optional[float] = None


class FrameObjectResult(BaseModel):
    """Object result on a single frame."""

    obj_id: int
    category_name: str
    color: str
    bbox: List[float]  # [x, y, w, h]
    mask_rle: Dict  # {"size": [H, W], "counts": "..."}
    area: int
    score: float


class FrameResult(BaseModel):
    """Result for a single frame."""

    frame_idx: int
    objects: List[FrameObjectResult]


class PromptResponse(BaseModel):
    """Response after adding a prompt."""

    frame_idx: int
    objects: List[FrameObjectResult]


# ============== Category Models ==============
class Category(BaseModel):
    """Category definition."""

    id: int
    name: str


class CategoryListResponse(BaseModel):
    """Response for category list."""

    categories: List[Category]


class UpdateCategoriesRequest(BaseModel):
    """Request to update categories."""

    categories: List[Category]


# ============== Export Models ==============
class ExportRequest(BaseModel):
    """Request to export COCO dataset."""

    sample_fps: float = 1.0
    output_dir: Optional[str] = None
    categories: Optional[List[Category]] = None


class ExportStatusResponse(BaseModel):
    """Response for export status."""

    task_id: str
    status: Literal["pending", "running", "completed", "failed"]
    progress: float = 0.0  # 0.0 to 1.0
    message: Optional[str] = None
    output_path: Optional[str] = None


# ============== Session State Models ==============
class SessionState(BaseModel):
    """Current state of an annotation session."""

    session_id: str
    video_name: str
    current_frame_idx: int
    total_frames: int
    objects: List[ObjectInfo]
    categories: List[Category]
