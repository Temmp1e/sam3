# Copyright (c) 2026. All Rights Reserved.
"""SAM3 Model Service - Singleton wrapper for SAM3 video predictor."""

import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from app.config import (
    DEFAULT_CATEGORIES,
    GPUS_TO_USE,
    SAM3_CHECKPOINT,
    get_color_for_obj_id,
)
from app.models.schemas import Category, FrameObjectResult

logger = logging.getLogger(__name__)


class SAM3Service:
    """Singleton service for SAM3 model inference."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """Ensure singleton pattern."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize SAM3 model (only once)."""
        if self._initialized:
            return

        logger.info("Initializing SAM3 model...")

        # Import SAM3 modules
        from sam3.model_builder import build_sam3_video_predictor

        self.predictor = build_sam3_video_predictor(
            checkpoint_path=SAM3_CHECKPOINT,
            gpus_to_use=GPUS_TO_USE,
        )

        # Session data: session_id -> session_data
        self._sessions: Dict[str, Dict[str, Any]] = {}

        # Object category mapping: session_id -> {obj_id -> category_name}
        self._obj_categories: Dict[str, Dict[int, str]] = {}

        # Categories per session
        self._session_categories: Dict[str, List[Category]] = {}

        self._initialized = True
        logger.info("SAM3 model initialized successfully.")

    def start_session(self, video_path: str) -> str:
        """Start a new annotation session for a video.

        Args:
            video_path: Path to the video file.

        Returns:
            session_id: Unique session identifier.
        """
        response = self.predictor.handle_request(
            request=dict(
                type="start_session",
                resource_path=video_path,
            )
        )
        session_id = response["session_id"]

        # Initialize session data
        self._sessions[session_id] = {
            "video_path": video_path,
            "propagated_frames": {},  # frame_idx -> outputs
        }
        self._obj_categories[session_id] = {}
        self._session_categories[session_id] = [
            Category(**cat) for cat in DEFAULT_CATEGORIES
        ]

        logger.info(f"Started session {session_id} for video: {video_path}")
        return session_id

    def close_session(self, session_id: str) -> bool:
        """Close an annotation session.

        Args:
            session_id: Session identifier.

        Returns:
            success: True if session was closed successfully.
        """
        try:
            self.predictor.handle_request(
                request=dict(
                    type="close_session",
                    session_id=session_id,
                )
            )
            self._sessions.pop(session_id, None)
            self._obj_categories.pop(session_id, None)
            self._session_categories.pop(session_id, None)
            logger.info(f"Closed session {session_id}")
            return True
        except Exception as e:
            logger.error(f"Error closing session {session_id}: {e}")
            return False

    def reset_session(self, session_id: str) -> bool:
        """Reset a session to initial state.

        Args:
            session_id: Session identifier.

        Returns:
            success: True if reset was successful.
        """
        try:
            self.predictor.handle_request(
                request=dict(
                    type="reset_session",
                    session_id=session_id,
                )
            )
            self._sessions[session_id]["propagated_frames"] = {}
            self._obj_categories[session_id] = {}
            logger.info(f"Reset session {session_id}")
            return True
        except Exception as e:
            logger.error(f"Error resetting session {session_id}: {e}")
            return False

    def add_text_prompt(
        self,
        session_id: str,
        frame_idx: int,
        text: str,
        category_name: Optional[str] = None,
    ) -> Tuple[int, List[FrameObjectResult]]:
        """Add a text prompt for detection.

        Args:
            session_id: Session identifier.
            frame_idx: Frame index to add prompt.
            text: Text description for detection.
            category_name: Category name for detected objects.

        Returns:
            Tuple of (frame_idx, list of object results).
        """
        response = self.predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=frame_idx,
                text=text,
            )
        )

        frame_idx = response["frame_index"]
        outputs = response["outputs"]

        # Parse outputs and assign categories
        results = self._parse_outputs(
            session_id, frame_idx, outputs, category_name or text
        )

        # Store in propagated frames
        self._sessions[session_id]["propagated_frames"][frame_idx] = outputs

        return frame_idx, results

    def add_click_prompt(
        self,
        session_id: str,
        frame_idx: int,
        obj_id: int,
        points: List[List[float]],
        labels: List[int],
        category_name: Optional[str] = None,
    ) -> Tuple[int, List[FrameObjectResult]]:
        """Add click prompts for an object.

        Args:
            session_id: Session identifier.
            frame_idx: Frame index.
            obj_id: Object ID (new or existing).
            points: List of [x, y] coordinates (relative 0-1).
            labels: List of labels (1=positive, 0=negative).
            category_name: Category name for the object.

        Returns:
            Tuple of (frame_idx, list of object results).
        """
        # Convert to tensors
        points_tensor = torch.tensor(points, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.int32)

        response = self.predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=frame_idx,
                points=points_tensor,
                point_labels=labels_tensor,
                obj_id=obj_id,
            )
        )

        frame_idx = response["frame_index"]
        outputs = response["outputs"]

        # Set category for new object
        if category_name and obj_id not in self._obj_categories.get(session_id, {}):
            if session_id not in self._obj_categories:
                self._obj_categories[session_id] = {}
            self._obj_categories[session_id][obj_id] = category_name

        # Parse outputs
        results = self._parse_outputs(session_id, frame_idx, outputs)

        # Store in propagated frames
        self._sessions[session_id]["propagated_frames"][frame_idx] = outputs

        return frame_idx, results

    def remove_object(self, session_id: str, obj_id: int) -> bool:
        """Remove an object from tracking.

        Args:
            session_id: Session identifier.
            obj_id: Object ID to remove.

        Returns:
            success: True if removal was successful.
        """
        try:
            self.predictor.handle_request(
                request=dict(
                    type="remove_object",
                    session_id=session_id,
                    obj_id=obj_id,
                )
            )
            self._obj_categories.get(session_id, {}).pop(obj_id, None)
            logger.info(f"Removed object {obj_id} from session {session_id}")
            return True
        except Exception as e:
            logger.error(f"Error removing object {obj_id}: {e}")
            return False

    def propagate(
        self,
        session_id: str,
        start_frame_idx: int,
        direction: str = "forward",
        max_frames: Optional[int] = None,
    ) -> Dict[int, List[FrameObjectResult]]:
        """Propagate annotations to other frames.

        Args:
            session_id: Session identifier.
            start_frame_idx: Starting frame index.
            direction: "forward", "backward", or "both".
            max_frames: Maximum number of frames to propagate.

        Returns:
            Dictionary mapping frame_idx to list of object results.
        """
        results_per_frame: Dict[int, List[FrameObjectResult]] = {}

        for response in self.predictor.handle_stream_request(
            request=dict(
                type="propagate_in_video",
                session_id=session_id,
                start_frame_index=start_frame_idx,
                propagation_direction=direction,
                max_frame_num_to_track=max_frames,
            )
        ):
            frame_idx = response["frame_index"]
            outputs = response["outputs"]

            # Parse and store
            results = self._parse_outputs(session_id, frame_idx, outputs)
            results_per_frame[frame_idx] = results

            # Store in session
            self._sessions[session_id]["propagated_frames"][frame_idx] = outputs

        return results_per_frame

    def get_frame_result(
        self, session_id: str, frame_idx: int
    ) -> Optional[List[FrameObjectResult]]:
        """Get the annotation result for a specific frame.

        Args:
            session_id: Session identifier.
            frame_idx: Frame index.

        Returns:
            List of object results or None if not available.
        """
        outputs = self._sessions.get(session_id, {}).get("propagated_frames", {}).get(
            frame_idx
        )
        if outputs is None:
            return None
        return self._parse_outputs(session_id, frame_idx, outputs)

    def get_all_frame_results(
        self, session_id: str
    ) -> Dict[int, List[FrameObjectResult]]:
        """Get all propagated frame results.

        Args:
            session_id: Session identifier.

        Returns:
            Dictionary mapping frame_idx to list of object results.
        """
        results = {}
        propagated = self._sessions.get(session_id, {}).get("propagated_frames", {})
        for frame_idx, outputs in propagated.items():
            results[frame_idx] = self._parse_outputs(session_id, frame_idx, outputs)
        return results

    def get_session_objects(self, session_id: str) -> List[Dict[str, Any]]:
        """Get list of all objects in a session.

        Args:
            session_id: Session identifier.

        Returns:
            List of object info dictionaries.
        """
        obj_cats = self._obj_categories.get(session_id, {})
        return [
            {
                "obj_id": obj_id,
                "category_name": cat_name,
                "color": get_color_for_obj_id(obj_id),
            }
            for obj_id, cat_name in obj_cats.items()
        ]

    def get_categories(self, session_id: str) -> List[Category]:
        """Get categories for a session.

        Args:
            session_id: Session identifier.

        Returns:
            List of categories.
        """
        return self._session_categories.get(session_id, [])

    def set_categories(self, session_id: str, categories: List[Category]) -> None:
        """Set categories for a session.

        Args:
            session_id: Session identifier.
            categories: List of categories.
        """
        self._session_categories[session_id] = categories

    def set_object_category(
        self, session_id: str, obj_id: int, category_name: str
    ) -> None:
        """Set category for an object.

        Args:
            session_id: Session identifier.
            obj_id: Object ID.
            category_name: Category name.
        """
        if session_id not in self._obj_categories:
            self._obj_categories[session_id] = {}
        self._obj_categories[session_id][obj_id] = category_name

    def _parse_outputs(
        self,
        session_id: str,
        frame_idx: int,
        outputs: Dict[str, Any],
        default_category: str = "unknown",
    ) -> List[FrameObjectResult]:
        """Parse SAM3 outputs into FrameObjectResult list.

        Args:
            session_id: Session identifier.
            frame_idx: Frame index.
            outputs: Raw outputs from SAM3.
            default_category: Default category for new objects.

        Returns:
            List of FrameObjectResult.
        """
        from pycocotools import mask as mask_utils

        results = []
        obj_cats = self._obj_categories.get(session_id, {})

        # outputs format: {obj_id: {"mask": tensor, "score": float, ...}}
        for obj_id, obj_output in outputs.items():
            # Get mask tensor
            mask = obj_output.get("mask")
            if mask is None:
                continue

            # Convert to numpy
            if isinstance(mask, torch.Tensor):
                mask_np = mask.cpu().numpy()
            else:
                mask_np = np.array(mask)

            # Ensure binary mask
            if mask_np.ndim > 2:
                mask_np = mask_np.squeeze()
            mask_binary = (mask_np > 0.5).astype(np.uint8)

            # Skip empty masks
            if mask_binary.sum() == 0:
                continue

            # Encode to RLE
            mask_fortran = np.asfortranarray(mask_binary)
            rle = mask_utils.encode(mask_fortran)
            rle["counts"] = rle["counts"].decode("utf-8")

            # Calculate bbox [x, y, w, h]
            bbox = mask_utils.toBbox(rle).tolist()

            # Calculate area
            area = int(mask_utils.area(rle))

            # Get score
            score = float(obj_output.get("score", 1.0))

            # Get category
            if obj_id not in obj_cats:
                obj_cats[obj_id] = default_category
                self._obj_categories[session_id] = obj_cats
            category_name = obj_cats[obj_id]

            results.append(
                FrameObjectResult(
                    obj_id=obj_id,
                    category_name=category_name,
                    color=get_color_for_obj_id(obj_id),
                    bbox=bbox,
                    mask_rle={"size": list(mask_binary.shape), "counts": rle["counts"]},
                    area=area,
                    score=score,
                )
            )

        return results


# Global service instance
_sam3_service: Optional[SAM3Service] = None


def get_sam3_service() -> SAM3Service:
    """Get or create the SAM3 service singleton.

    Returns:
        SAM3Service instance.
    """
    global _sam3_service
    if _sam3_service is None:
        _sam3_service = SAM3Service()
    return _sam3_service
