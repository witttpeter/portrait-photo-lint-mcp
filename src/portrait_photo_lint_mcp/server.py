"""FastMCP stdio server exposing portrait photo lint and proportion tools."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from .core import (
    compare_progress_photos as _compare_progress_photos,
    compute_facial_proportions as _compute_facial_proportions,
    lint_portrait_photo_spec as _lint_portrait_photo_spec,
)

mcp = FastMCP("portrait-photo-lint-mcp")


@mcp.tool()
def lint_portrait_photo_spec(
    image_path: str | None = None,
    width: int | None = None,
    height: int | None = None,
    yaw_deg: float | None = None,
    pitch_deg: float | None = None,
    roll_deg: float | None = None,
    sharpness_score: float | None = None,
    exposure_mean: float | None = None,
    saturated_pct: float | None = None,
    face_area_ratio: float | None = None,
) -> str:
    """Validate portrait photo capture quality against deterministic thresholds.

    Optionally reads PNG/JPEG dimensions from a local file path using stdlib
    header parsing, and checks pose angles, sharpness, exposure, highlight
    clipping, and face framing. Returns formatted JSON with status, readiness
    score (0-100), metrics, errors with fix guidance, and warnings.
    """
    result = _lint_portrait_photo_spec(
        image_path=image_path,
        width=width,
        height=height,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        sharpness_score=sharpness_score,
        exposure_mean=exposure_mean,
        saturated_pct=saturated_pct,
        face_area_ratio=face_area_ratio,
    )
    return json.dumps(result, indent=2)


@mcp.tool()
def compute_facial_proportions(landmarks: dict[str, Any]) -> str:
    """Compute roll-normalized 2D frontal facial proportions from landmark coordinates.

    Accepts a mapping of landmark names to [x, y] or {"x": x, "y": y} points.
    Required keys: left_eye_outer, left_eye_inner, right_eye_inner, right_eye_outer,
    forehead_top, brow_center, nose_base, chin_bottom, left_cheek, right_cheek,
    nose_left, nose_right, mouth_left, mouth_right. Optional: lip_center.
    Returns formatted JSON with width ratios, facial thirds, symmetry score, and
    the roll angle correction applied.
    """
    result = _compute_facial_proportions(landmarks)
    return json.dumps(result, indent=2)


@mcp.tool()
def compare_progress_photos(
    baseline: dict[str, Any],
    followup: dict[str, Any],
) -> str:
    """Compare capture comparability and optional 2D proportions between two progress photos.

    Gates comparability on yaw, pitch, face area ratio, and exposure deltas.
    When both inputs provide a landmarks dictionary, computes deterministic
    proportion deltas and relative percentage changes.
    """
    result = _compare_progress_photos(baseline, followup)
    return json.dumps(result, indent=2)


def main() -> None:
    """Run the portrait-photo-lint-mcp stdio server."""
    mcp.run()


if __name__ == "__main__":
    main()
