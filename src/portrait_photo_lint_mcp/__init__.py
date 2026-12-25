"""Local MCP server for portrait photo linting and deterministic facial proportions."""

from .core import (
    compare_progress_photos,
    compute_facial_proportions,
    inspect_image_header,
    lint_portrait_photo_spec,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "inspect_image_header",
    "lint_portrait_photo_spec",
    "compute_facial_proportions",
    "compare_progress_photos",
]
