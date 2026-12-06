"""Torch-free saliency paths, safe to import for availability checks."""

from pathlib import Path


DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent / "results" / "checkpoints" / "best_resnet50.pth"
)
