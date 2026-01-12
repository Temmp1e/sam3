# Copyright (c) 2026. All Rights Reserved.
"""Configuration for SAM3 Annotator Backend."""

import os
from pathlib import Path
from typing import List

# Server configuration
HOST = "0.0.0.0"
PORT = 8888

# SAM3 model configuration
SAM3_CHECKPOINT = "/root/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt"
GPUS_TO_USE = [0]

# Video directories
VIDEO_DIRS: List[str] = [
    "/workspace/sam3/assets/videos/202601",
    "/workspace/sam3/assets/videos/merged",
    "/workspace/sam3/assets/videos",
]

# Output directory for COCO dataset
OUTPUT_DIR = "/workspace/sam3/data/output_dataset"

# Default categories
DEFAULT_CATEGORIES = [
    {"id": 1, "name": "curb"},
    {"id": 2, "name": "road"},
    {"id": 3, "name": "sidewalk"},
]

# Default export settings
DEFAULT_SAMPLE_FPS = 1.0

# Colors for visualization (for each object ID)
OBJECT_COLORS = [
    "#FF6B6B",  # Red
    "#4ECDC4",  # Teal
    "#45B7D1",  # Blue
    "#96CEB4",  # Green
    "#FFEAA7",  # Yellow
    "#DDA0DD",  # Plum
    "#98D8C8",  # Mint
    "#F7DC6F",  # Gold
    "#BB8FCE",  # Purple
    "#85C1E9",  # Light Blue
]


def get_color_for_obj_id(obj_id: int) -> str:
    """Get a consistent color for an object ID."""
    return OBJECT_COLORS[obj_id % len(OBJECT_COLORS)]


# Ensure output directory exists
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
