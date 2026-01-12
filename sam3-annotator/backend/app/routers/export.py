# Copyright (c) 2026. All Rights Reserved.
"""Export API routes."""

import logging
import threading
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from app.config import OUTPUT_DIR
from app.models.schemas import (
    Category,
    ExportRequest,
    ExportStatusResponse,
)
from app.services.coco_exporter import (
    COCOExporter,
    create_export_task,
    get_export_task,
    update_export_task,
)
from app.services.frame_service import find_video_path
from app.services.sam3_service import SAM3Service, get_sam3_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/export", tags=["export"])


def run_export_task(
    task_id: str,
    session_id: str,
    video_path: str,
    sample_fps: float,
    output_dir: str,
    categories: list,
    sam3: SAM3Service,
):
    """Background task to run export.

    Args:
        task_id: Export task ID.
        session_id: Session identifier.
        video_path: Path to video.
        sample_fps: Sampling rate.
        output_dir: Output directory.
        categories: List of categories.
        sam3: SAM3 service instance.
    """
    try:
        update_export_task(task_id, status="running", progress=0.0)

        # Create exporter
        exporter = COCOExporter(output_dir=output_dir, categories=categories)

        # Set categories
        cat_list = [Category(**cat) if isinstance(cat, dict) else cat for cat in categories]
        exporter.set_categories(cat_list)

        # Get all frame results
        frame_results = sam3.get_all_frame_results(session_id)

        if not frame_results:
            update_export_task(
                task_id,
                status="failed",
                error="No frame results found. Please propagate annotations first.",
            )
            return

        # Progress callback
        def progress_callback(progress: float, message: str):
            update_export_task(task_id, progress=progress, message=message)

        # Export
        stats = exporter.export_video(
            video_path=video_path,
            frame_results=frame_results,
            sample_fps=sample_fps,
            progress_callback=progress_callback,
        )

        # Save annotations
        output_path = exporter.save()

        update_export_task(
            task_id,
            status="completed",
            progress=1.0,
            message=f"Exported {stats['exported_frames']} frames with {stats['annotation_count']} annotations",
            output_path=output_path,
        )

        logger.info(f"Export task {task_id} completed: {stats}")

    except Exception as e:
        logger.error(f"Export task {task_id} failed: {e}")
        update_export_task(task_id, status="failed", error=str(e))


@router.post("/{session_id}", response_model=ExportStatusResponse)
async def start_export(
    session_id: str,
    request: ExportRequest,
    video_name: str,
    background_tasks: BackgroundTasks,
    sam3: SAM3Service = Depends(get_sam3_service),
):
    """Start exporting annotations to COCO format.

    Args:
        session_id: Session identifier.
        request: ExportRequest.
        video_name: Video filename.
        background_tasks: FastAPI background tasks.
        sam3: SAM3 service instance.

    Returns:
        ExportStatusResponse with task_id.
    """
    video_path = find_video_path(video_name)
    if not video_path:
        raise HTTPException(status_code=404, detail=f"Video not found: {video_name}")

    output_dir = request.output_dir or OUTPUT_DIR

    # Get categories
    if request.categories:
        categories = [cat.model_dump() for cat in request.categories]
    else:
        categories = [cat.model_dump() for cat in sam3.get_categories(session_id)]

    # Create task
    task_id = create_export_task(video_path, output_dir)

    # Start background task
    background_tasks.add_task(
        run_export_task,
        task_id,
        session_id,
        video_path,
        request.sample_fps,
        output_dir,
        categories,
        sam3,
    )

    return ExportStatusResponse(
        task_id=task_id,
        status="pending",
        progress=0.0,
        message="Export task started",
    )


@router.get("/{task_id}/status", response_model=ExportStatusResponse)
async def get_export_status(task_id: str):
    """Get export task status.

    Args:
        task_id: Export task ID.

    Returns:
        ExportStatusResponse with current status.
    """
    task = get_export_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")

    return ExportStatusResponse(
        task_id=task.task_id,
        status=task.status,
        progress=task.progress,
        message=task.message,
        output_path=task.output_path,
    )
