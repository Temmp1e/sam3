# Copyright (c) 2026. All Rights Reserved.
"""COCO format dataset exporter."""

import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import OUTPUT_DIR
from app.models.schemas import Category, FrameObjectResult
from app.services.frame_service import extract_frame, get_video_info, save_frame_as_image

logger = logging.getLogger(__name__)


class COCOExporter:
    """Export annotations to COCO format dataset."""

    def __init__(
        self,
        output_dir: Optional[str] = None,
        categories: Optional[List[Category]] = None,
    ):
        """Initialize exporter.

        Args:
            output_dir: Output directory for dataset.
            categories: List of categories.
        """
        self.output_dir = output_dir or OUTPUT_DIR
        self.categories = categories or []

        # Create directory structure
        self.images_dir = os.path.join(self.output_dir, "images")
        self.annotations_dir = os.path.join(self.output_dir, "annotations")
        Path(self.images_dir).mkdir(parents=True, exist_ok=True)
        Path(self.annotations_dir).mkdir(parents=True, exist_ok=True)

        # COCO structure
        self.coco_data: Dict[str, Any] = {
            "info": {
                "description": "SAM3 Auto-Annotation Dataset",
                "version": "1.0",
                "year": datetime.now().year,
                "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "contributor": "SAM3 Batch Annotator",
            },
            "licenses": [{"id": 1, "name": "Unknown", "url": ""}],
            "images": [],
            "annotations": [],
            "categories": [],
        }

        self._image_id_counter = 1
        self._annotation_id_counter = 1

    def set_categories(self, categories: List[Category]) -> None:
        """Set categories for export.

        Args:
            categories: List of categories.
        """
        self.categories = categories
        self.coco_data["categories"] = [
            {"id": cat.id, "name": cat.name} for cat in categories
        ]

    def add_frame(
        self,
        video_path: str,
        frame_idx: int,
        objects: List[FrameObjectResult],
        video_fps: float,
    ) -> int:
        """Add a frame and its annotations to the dataset.

        Args:
            video_path: Path to source video.
            frame_idx: Frame index in video.
            objects: List of object results.
            video_fps: Video FPS (for naming).

        Returns:
            Image ID.
        """
        # Extract frame
        frame = extract_frame(video_path, frame_idx)
        height, width = frame.shape[:2]

        # Generate filename
        video_name = Path(video_path).stem
        image_filename = f"{video_name}_{frame_idx:06d}.jpg"
        image_path = os.path.join(self.images_dir, image_filename)

        # Save image
        save_frame_as_image(frame, image_path)

        # Add image entry
        image_id = self._image_id_counter
        self._image_id_counter += 1

        self.coco_data["images"].append(
            {
                "file_name": image_filename,
                "width": width,
                "height": height,
                "id": image_id,
            }
        )

        # Add annotations
        for obj in objects:
            self._add_annotation(image_id, obj)

        return image_id

    def _add_annotation(
        self, image_id: int, obj: FrameObjectResult
    ) -> int:
        """Add an annotation for an object.

        Args:
            image_id: Image ID.
            obj: Object result.

        Returns:
            Annotation ID.
        """
        # Find category ID
        category_id = 1  # default
        for cat in self.categories:
            if cat.name == obj.category_name:
                category_id = cat.id
                break

        annotation_id = self._annotation_id_counter
        self._annotation_id_counter += 1

        self.coco_data["annotations"].append(
            {
                "id": annotation_id,
                "image_id": image_id,
                "category_id": category_id,
                "category_name": obj.category_name,
                "bbox": obj.bbox,
                "segmentation": obj.mask_rle,
                "area": obj.area,
                "score": obj.score,
                "iscrowd": 0,
            }
        )

        return annotation_id

    def export_video(
        self,
        video_path: str,
        frame_results: Dict[int, List[FrameObjectResult]],
        sample_fps: float = 1.0,
        progress_callback: Optional[callable] = None,
    ) -> Dict[str, Any]:
        """Export a video's annotations.

        Args:
            video_path: Path to video.
            frame_results: Dictionary of frame_idx -> object results.
            sample_fps: Sampling rate (frames per second).
            progress_callback: Optional callback(progress: float, message: str).

        Returns:
            Export statistics.
        """
        video_info = get_video_info(video_path)
        video_fps = video_info.fps
        total_frames = video_info.total_frames

        # Calculate frame indices to sample
        if sample_fps <= 0 or sample_fps >= video_fps:
            # Use all available frames
            frame_indices = sorted(frame_results.keys())
        else:
            # Sample at specified FPS
            frame_interval = int(video_fps / sample_fps)
            frame_indices = [
                idx
                for idx in range(0, total_frames, frame_interval)
                if idx in frame_results
            ]

        # Export frames
        exported_count = 0
        annotation_count = 0

        for i, frame_idx in enumerate(frame_indices):
            objects = frame_results.get(frame_idx, [])

            if objects:  # Only export frames with annotations
                self.add_frame(video_path, frame_idx, objects, video_fps)
                exported_count += 1
                annotation_count += len(objects)

            if progress_callback:
                progress = (i + 1) / len(frame_indices)
                progress_callback(
                    progress, f"Exported frame {frame_idx}/{total_frames}"
                )

        return {
            "video_name": video_info.name,
            "total_frames": total_frames,
            "sampled_frames": len(frame_indices),
            "exported_frames": exported_count,
            "annotation_count": annotation_count,
        }

    def save(self) -> str:
        """Save COCO annotations to file.

        Returns:
            Path to annotations file.
        """
        annotations_path = os.path.join(
            self.annotations_dir, "annotations.json"
        )

        with open(annotations_path, "w", encoding="utf-8") as f:
            json.dump(self.coco_data, f, indent=2)

        logger.info(f"Saved annotations to {annotations_path}")
        return annotations_path

    def get_stats(self) -> Dict[str, int]:
        """Get export statistics.

        Returns:
            Statistics dictionary.
        """
        return {
            "image_count": len(self.coco_data["images"]),
            "annotation_count": len(self.coco_data["annotations"]),
            "category_count": len(self.coco_data["categories"]),
        }


class ExportTask:
    """Background export task."""

    def __init__(self, task_id: str, video_path: str, output_dir: str):
        """Initialize export task.

        Args:
            task_id: Unique task identifier.
            video_path: Path to video.
            output_dir: Output directory.
        """
        self.task_id = task_id
        self.video_path = video_path
        self.output_dir = output_dir
        self.status = "pending"
        self.progress = 0.0
        self.message = ""
        self.output_path: Optional[str] = None
        self.error: Optional[str] = None


# Global task storage
_export_tasks: Dict[str, ExportTask] = {}


def create_export_task(video_path: str, output_dir: str) -> str:
    """Create a new export task.

    Args:
        video_path: Path to video.
        output_dir: Output directory.

    Returns:
        Task ID.
    """
    task_id = str(uuid.uuid4())
    _export_tasks[task_id] = ExportTask(task_id, video_path, output_dir)
    return task_id


def get_export_task(task_id: str) -> Optional[ExportTask]:
    """Get export task by ID.

    Args:
        task_id: Task ID.

    Returns:
        ExportTask or None.
    """
    return _export_tasks.get(task_id)


def update_export_task(
    task_id: str,
    status: Optional[str] = None,
    progress: Optional[float] = None,
    message: Optional[str] = None,
    output_path: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    """Update export task status.

    Args:
        task_id: Task ID.
        status: New status.
        progress: Progress (0-1).
        message: Status message.
        output_path: Output file path.
        error: Error message.
    """
    task = _export_tasks.get(task_id)
    if task:
        if status:
            task.status = status
        if progress is not None:
            task.progress = progress
        if message:
            task.message = message
        if output_path:
            task.output_path = output_path
        if error:
            task.error = error
