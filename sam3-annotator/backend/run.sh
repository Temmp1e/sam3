#!/bin/bash
# Start SAM3 Annotator Backend

set -e

# Change to backend directory
cd "$(dirname "$0")"

# Add sam3 to PYTHONPATH
export PYTHONPATH="/workspace/sam3:$PYTHONPATH"

# Set CUDA device (optional)
# export CUDA_VISIBLE_DEVICES=0

# Start server
echo "Starting SAM3 Annotator Backend on port 8888..."
python -m uvicorn app.main:app --host 0.0.0.0 --port 8888 --reload
