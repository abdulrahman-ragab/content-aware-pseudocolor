"""Shared, lossless image preparation for pseudocolor methods."""

from .preprocessing import discover_pngs, read_grayscale

__all__ = ["discover_pngs", "read_grayscale"]
