# Copyright (c) 2026. All Rights Reserved.
"""Session and annotation API routes."""

import logging
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from app.models.schemas import (
    Category,
    CategoryListResponse,
    ClickPromptRequest,
    FrameObjectResult,
    FrameResult,
    MultiClickPromptRequest,
    PromptResponse,
    PropagateRequest,
    SessionState,
    StartSessionRequest,
    StartSessionResponse,
    TextPromptRequest,
    UpdateCategoriesRequest,
)
from app.services.frame_service import (
    extract_frame,
    find_video_path,
    frame_to_jpeg_bytes,
    get_video_info,
    render_frame_with_masks,
)
from app.services.sam3_service import SAM3Service, get_sam3_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/session", tags=["session"])


# ============== Session Management ==============


@router.post("/start", response_model=StartSessionResponse)
async def start_session(
    request: StartSessionRequest,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Start a new annotation session for a video.

    Args:
        request: StartSessionRequest with video_name.
        sam3: SAM3 service instance.

    Returns:
        StartSessionResponse with session_id and video info.
    """
    video_path = find_video_path(request.video_name)
    if not video_path:
        raise HTTPException(
            status_code=404, detail=f"Video not found: {request.video_name}"
        )

    try:
        session_id = sam3.start_session(video_path)
        video_info = get_video_info(video_path)
        return StartSessionResponse(session_id=session_id, video_info=video_info)
    except Exception as e:
        logger.error(f"Error starting session for {request.video_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{session_id}")
async def close_session(
    session_id: str,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Close an annotation session.

    Args:
        session_id: Session identifier.
        sam3: SAM3 service instance.

    Returns:
        Success message.
    """
    try:
        success = sam3.close_session(session_id)
        if not success:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"success": True, "message": f"Session {session_id} closed"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error closing session {session_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{session_id}/reset")
async def reset_session(
    session_id: str,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Reset a session to initial state.

    Args:
        session_id: Session identifier.
        sam3: SAM3 service instance.

    Returns:
        Success message.
    """
    try:
        success = sam3.reset_session(session_id)
        if not success:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"success": True, "message": f"Session {session_id} reset"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error resetting session {session_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Prompt Operations ==============


@router.post("/{session_id}/prompt/text", response_model=PromptResponse)
async def add_text_prompt(
    session_id: str,
    request: TextPromptRequest,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Add a text prompt for detection.

    Args:
        session_id: Session identifier.
        request: TextPromptRequest with frame_idx and text.
        sam3: SAM3 service instance.

    Returns:
        PromptResponse with detected objects.
    """
    try:
        frame_idx, objects = sam3.add_text_prompt(
            session_id=session_id,
            frame_idx=request.frame_idx,
            text=request.text,
            category_name=request.category_name,
        )
        return PromptResponse(frame_idx=frame_idx, objects=objects)
    except Exception as e:
        logger.error(f"Error adding text prompt: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{session_id}/prompt/click", response_model=PromptResponse)
async def add_click_prompt(
    session_id: str,
    request: ClickPromptRequest,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Add a single click prompt.

    Args:
        session_id: Session identifier.
        request: ClickPromptRequest.
        sam3: SAM3 service instance.

    Returns:
        PromptResponse with updated objects.
    """
    try:
        points = [[request.x, request.y]]
        labels = [1 if request.is_positive else 0]

        frame_idx, objects = sam3.add_click_prompt(
            session_id=session_id,
            frame_idx=request.frame_idx,
            obj_id=request.obj_id,
            points=points,
            labels=labels,
            category_name=request.category_name,
        )
        return PromptResponse(frame_idx=frame_idx, objects=objects)
    except Exception as e:
        logger.error(f"Error adding click prompt: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{session_id}/prompt/clicks", response_model=PromptResponse)
async def add_multi_click_prompt(
    session_id: str,
    request: MultiClickPromptRequest,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Add multiple click prompts at once.

    Args:
        session_id: Session identifier.
        request: MultiClickPromptRequest.
        sam3: SAM3 service instance.

    Returns:
        PromptResponse with updated objects.
    """
    try:
        frame_idx, objects = sam3.add_click_prompt(
            session_id=session_id,
            frame_idx=request.frame_idx,
            obj_id=request.obj_id,
            points=request.points,
            labels=request.labels,
            category_name=request.category_name,
        )
        return PromptResponse(frame_idx=frame_idx, objects=objects)
    except Exception as e:
        logger.error(f"Error adding multi-click prompt: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Object Operations ==============


@router.delete("/{session_id}/object/{obj_id}")
async def remove_object(
    session_id: str,
    obj_id: int,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Remove an object from tracking.

    Args:
        session_id: Session identifier.
        obj_id: Object ID to remove.
        sam3: SAM3 service instance.

    Returns:
        Success message.
    """
    try:
        success = sam3.remove_object(session_id, obj_id)
        if not success:
            raise HTTPException(status_code=404, detail="Object not found")
        return {"success": True, "message": f"Object {obj_id} removed"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error removing object {obj_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/{session_id}/object/{obj_id}/category")
async def set_object_category(
    session_id: str,
    obj_id: int,
    category_name: str,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Set category for an object.

    Args:
        session_id: Session identifier.
        obj_id: Object ID.
        category_name: New category name.
        sam3: SAM3 service instance.

    Returns:
        Success message.
    """
    try:
        sam3.set_object_category(session_id, obj_id, category_name)
        return {"success": True, "message": f"Category set to {category_name}"}
    except Exception as e:
        logger.error(f"Error setting category: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Propagation ==============


@router.post("/{session_id}/propagate")
async def propagate_annotations(
    session_id: str,
    request: PropagateRequest,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Propagate annotations to other frames.

    Args:
        session_id: Session identifier.
        request: PropagateRequest.
        sam3: SAM3 service instance.

    Returns:
        Dictionary of frame results.
    """
    try:
        results = sam3.propagate(
            session_id=session_id,
            start_frame_idx=request.start_frame_idx,
            direction=request.direction,
            max_frames=request.max_frames,
        )
        # Convert to serializable format
        return {
            "frame_count": len(results),
            "frames": {
                str(frame_idx): [obj.model_dump() for obj in objs]
                for frame_idx, objs in results.items()
            },
        }
    except Exception as e:
        logger.error(f"Error propagating: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Frame Results ==============


@router.get("/{session_id}/frame/{frame_idx}/result", response_model=FrameResult)
async def get_frame_result(
    session_id: str,
    frame_idx: int,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Get annotation result for a specific frame.

    Args:
        session_id: Session identifier.
        frame_idx: Frame index.
        sam3: SAM3 service instance.

    Returns:
        FrameResult with objects.
    """
    try:
        objects = sam3.get_frame_result(session_id, frame_idx)
        if objects is None:
            objects = []
        return FrameResult(frame_idx=frame_idx, objects=objects)
    except Exception as e:
        logger.error(f"Error getting frame result: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{session_id}/frame/{frame_idx}/image")
async def get_frame_with_masks(
    session_id: str,
    frame_idx: int,
    video_name: str,
    alpha: float = 0.5,
    quality: int = 85,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Get frame image with mask overlays.

    Args:
        session_id: Session identifier.
        frame_idx: Frame index.
        video_name: Video filename.
        alpha: Mask transparency.
        quality: JPEG quality.
        sam3: SAM3 service instance.

    Returns:
        JPEG image with masks overlaid.
    """
    video_path = find_video_path(video_name)
    if not video_path:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_name}")

    try:
        # Get frame
        frame = extract_frame(video_path, frame_idx)

        # Get masks
        objects = sam3.get_frame_result(session_id, frame_idx)

        if objects:
            frame = render_frame_with_masks(frame, objects, alpha=alpha)

        jpeg_bytes = frame_to_jpeg_bytes(frame, quality)

        return Response(
            content=jpeg_bytes,
            media_type="image/jpeg",
            headers={
                "X-Frame-Index": str(frame_idx),
                "X-Object-Count": str(len(objects) if objects else 0),
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error rendering frame with masks: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Category Management ==============


@router.get("/{session_id}/categories", response_model=CategoryListResponse)
async def get_categories(
    session_id: str,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Get categories for a session.

    Args:
        session_id: Session identifier.
        sam3: SAM3 service instance.

    Returns:
        CategoryListResponse with categories.
    """
    try:
        categories = sam3.get_categories(session_id)
        return CategoryListResponse(categories=categories)
    except Exception as e:
        logger.error(f"Error getting categories: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/{session_id}/categories")
async def update_categories(
    session_id: str,
    request: UpdateCategoriesRequest,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Update categories for a session.

    Args:
        session_id: Session identifier.
        request: UpdateCategoriesRequest.
        sam3: SAM3 service instance.

    Returns:
        Success message.
    """
    try:
        sam3.set_categories(session_id, request.categories)
        return {"success": True, "message": "Categories updated"}
    except Exception as e:
        logger.error(f"Error updating categories: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============== Session State ==============


@router.get("/{session_id}/state", response_model=SessionState)
async def get_session_state(
    session_id: str,
    video_name: str,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Get current session state.

    Args:
        session_id: Session identifier.
        video_name: Video filename.
        sam3: SAM3 service instance.

    Returns:
        SessionState with current info.
    """
    video_path = find_video_path(video_name)
    if not video_path:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_name}")

    try:
        video_info = get_video_info(video_path)
        objects = sam3.get_session_objects(session_id)
        categories = sam3.get_categories(session_id)

        return SessionState(
            session_id=session_id,
            video_name=video_name,
            current_frame_idx=0,
            total_frames=video_info.total_frames,
            objects=[
                {
                    "obj_id": obj["obj_id"],
                    "category_name": obj["category_name"],
                    "color": obj["color"],
                }
                for obj in objects
            ],
            categories=categories,
        )
    except Exception as e:
        logger.error(f"Error getting session state: {e}")
        raise HTTPException(status_code=500, detail=str(e))
