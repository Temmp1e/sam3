# Copyright (c) 2026. All Rights Reserved.
"""SAM3 Annotator Backend - Main FastAPI Application."""

import logging
import os
import sys

# Add sam3 to path
sys.path.insert(0, "/workspace/sam3")

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import HOST, PORT
from app.routers import export, session, videos

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup/shutdown events."""
    # Startup
    logger.info("Starting SAM3 Annotator Backend...")
    logger.info(f"Server will be available at http://{HOST}:{PORT}")

    # Pre-load SAM3 model (optional, can be lazy loaded on first request)
    # from app.services.sam3_service import get_sam3_service
    # get_sam3_service()

    yield

    # Shutdown
    logger.info("Shutting down SAM3 Annotator Backend...")


# Create FastAPI app
app = FastAPI(
    title="SAM3 Annotator API",
    description="Interactive video annotation with SAM3 model",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "*",  # Allow all origins for development
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(videos.router)
app.include_router(session.router)
app.include_router(export.router)


@app.get("/")
async def root():
    """Root endpoint - health check."""
    return {
        "status": "ok",
        "service": "SAM3 Annotator API",
        "version": "1.0.0",
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=HOST,
        port=PORT,
        reload=False,
        workers=1,  # Single worker for GPU model
    )
