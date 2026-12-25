"""Deterministic local helpers for portrait photo capture linting and 2D proportions."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, Mapping, Sequence

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SOF_MARKERS = frozenset(
    {
        0xC0,  # SOF0 (Baseline DCT)
        0xC1,  # SOF1 (Extended sequential DCT)
        0xC2,  # SOF2 (Progressive DCT)
        0xC3,  # SOF3 (Lossless)
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
)
JPEG_STANDALONE_MARKERS = frozenset({0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9})

REQUIRED_LANDMARKS: tuple[str, ...] = (
    "left_eye_outer",
    "left_eye_inner",
    "right_eye_inner",
    "right_eye_outer",
    "forehead_top",
    "brow_center",
    "nose_base",
    "chin_bottom",
    "left_cheek",
    "right_cheek",
    "nose_left",
    "nose_right",
    "mouth_left",
    "mouth_right",
)

SYMMETRY_PAIRS: tuple[tuple[str, str], ...] = (
    ("left_eye_outer", "right_eye_outer"),
    ("left_eye_inner", "right_eye_inner"),
    ("left_cheek", "right_cheek"),
    ("nose_left", "nose_right"),
    ("mouth_left", "mouth_right"),
)

PointInput = Sequence[float] | Mapping[str, float]


def _parse_png_dimensions(data: bytes) -> tuple[int, int]:
    """Extract (width, height) from a PNG IHDR chunk."""
    if len(data) < 24:
        raise ValueError("INVALID_PNG_HEADER: PNG file is truncated before IHDR dimensions.")
    chunk_length = struct.unpack(">I", data[8:12])[0]
    chunk_type = data[12:16]
    if chunk_type != b"IHDR" or chunk_length < 8:
        raise ValueError("INVALID_PNG_HEADER: First PNG chunk is not a valid IHDR header.")
    width, height = struct.unpack(">II", data[16:24])
    if width <= 0 or height <= 0:
        raise ValueError(f"INVALID_PNG_DIMENSIONS: Got width={width}, height={height}.")
    return width, height


def _parse_jpeg_dimensions(data: bytes) -> tuple[int, int]:
    """Extract (width, height) from a JPEG SOF frame header."""
    length = len(data)
    offset = 2
    while offset < length:
        if data[offset] != 0xFF:
            raise ValueError(f"INVALID_JPEG_HEADER: Expected marker prefix 0xFF at byte {offset}.")
        while offset < length and data[offset] == 0xFF:
            offset += 1
        if offset >= length:
            break
        marker = data[offset]
        offset += 1

        if marker in JPEG_STANDALONE_MARKERS:
            if marker == 0xD9:  # EOI
                break
            continue
        if marker == 0xDA:  # SOS
            break

        if offset + 2 > length:
            raise ValueError("INVALID_JPEG_HEADER: Truncated segment length.")
        segment_length = struct.unpack(">H", data[offset : offset + 2])[0]
        if segment_length < 2 or offset + segment_length > length:
            raise ValueError(
                f"INVALID_JPEG_HEADER: Segment length {segment_length} out of bounds at byte {offset}."
            )

        if marker in JPEG_SOF_MARKERS:
            if segment_length < 7:
                raise ValueError("INVALID_JPEG_HEADER: SOF segment is too short for dimensions.")
            height, width = struct.unpack(">HH", data[offset + 3 : offset + 7])
            if width <= 0 or height <= 0:
                raise ValueError(f"INVALID_JPEG_DIMENSIONS: Got width={width}, height={height}.")
            return width, height

        offset += segment_length

    raise ValueError("INVALID_JPEG_HEADER: No SOF frame header found in JPEG stream.")


def inspect_image_header(image_path: str) -> dict[str, Any]:
    """Parse PNG or JPEG dimensions from a local file header using only the stdlib.

    Args:
        image_path: Path to a local PNG or JPEG file.

    Returns:
        Dictionary with path, format, width, height, file_bytes, and aspect_ratio.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the path is not a file, is empty, uses an unsupported format,
            or has a malformed PNG/JPEG header.
    """
    path = Path(image_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"IMAGE_NOT_FOUND: File does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"IMAGE_NOT_A_FILE: Path is not a regular file: {path}")

    data = path.read_bytes()
    file_bytes = len(data)
    if file_bytes == 0:
        raise ValueError(f"IMAGE_EMPTY: File is empty: {path}")

    if data.startswith(PNG_SIGNATURE):
        fmt = "png"
        width, height = _parse_png_dimensions(data)
    elif data.startswith(b"\xff\xd8"):
        fmt = "jpeg"
        width, height = _parse_jpeg_dimensions(data)
    else:
        raise ValueError(
            f"UNSUPPORTED_FORMAT: Only PNG and JPEG headers are supported for {path.name}."
        )

    return {
        "path": str(path),
        "format": fmt,
        "width": width,
        "height": height,
        "file_bytes": file_bytes,
        "aspect_ratio": round(width / height, 4),
    }


def _check_range(name: str, value: float | None, low: float, high: float) -> None:
    if value is None:
        return
    if not math.isfinite(value) or value < low or value > high:
        raise ValueError(f"OUT_OF_RANGE: {name} must be within [{low}, {high}], got {value}.")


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
) -> dict[str, Any]:
    """Evaluate a portrait photo against deterministic capture-readiness thresholds.

    Accepts a local PNG/JPEG path (read via stdlib header parsing) and/or explicit
    capture metadata. Returns status ("pass" | "warn" | "reject"), a deterministic
    0-100 readiness_score, normalized metrics, errors with fix guidance, and warnings.
    """
    header_info: dict[str, Any] | None = None
    if image_path is not None:
        header_info = inspect_image_header(image_path)
        if width is None:
            width = header_info["width"]
        if height is None:
            height = header_info["height"]

    _check_range("sharpness_score", sharpness_score, 0.0, 100.0)
    _check_range("exposure_mean", exposure_mean, 0.0, 255.0)
    _check_range("saturated_pct", saturated_pct, 0.0, 100.0)
    _check_range("face_area_ratio", face_area_ratio, 0.0, 1.0)

    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    score = 100

    aspect_ratio: float | None = None
    short_side: int | None = None
    if width is not None or height is not None:
        if width is None or height is None:
            raise ValueError("INVALID_DIMENSIONS: Provide both width and height together.")
        if width <= 0 or height <= 0:
            raise ValueError(f"INVALID_DIMENSIONS: width and height must be positive, got {width}x{height}.")
        short_side = min(width, height)
        aspect_ratio = round(width / height, 4)
        if short_side < 320:
            errors.append(
                {
                    "code": "LOW_RESOLUTION",
                    "message": f"Shortest edge is {short_side}px (minimum 320px).",
                    "fix": "Retake or export at least 640px on the shortest edge without heavy downscaling.",
                }
            )
            score -= 25
        elif short_side < 640:
            warnings.append(
                {
                    "code": "SUBOPTIMAL_RESOLUTION",
                    "message": f"Shortest edge is {short_side}px (recommended >= 640px).",
                    "fix": "Use a higher-resolution capture for cleaner landmark placement.",
                }
            )
            score -= 10

        if aspect_ratio < 0.45 or aspect_ratio > 2.2:
            warnings.append(
                {
                    "code": "EXTREME_ASPECT_RATIO",
                    "message": f"Aspect ratio is {aspect_ratio} (recommended 0.45 to 2.2).",
                    "fix": "Crop closer to a standard portrait framing such as 3:4 or 4:5.",
                }
            )
            score -= 8

    if yaw_deg is not None:
        abs_yaw = abs(float(yaw_deg))
        if abs_yaw > 6.0:
            errors.append(
                {
                    "code": "EXCESSIVE_YAW",
                    "message": f"|yaw_deg| is {round(abs_yaw, 2)} deg (exceeds 6.0 deg limit).",
                    "fix": "Turn your head directly toward the camera until |yaw| <= 2 deg; yaw above 6 deg distorts frontal symmetry.",
                }
            )
            score -= 30
        elif abs_yaw > 2.0:
            warnings.append(
                {
                    "code": "SLIGHT_YAW",
                    "message": f"|yaw_deg| is {round(abs_yaw, 2)} deg (ideal <= 2.0 deg).",
                    "fix": "Square both ears evenly to the lens for the most repeatable frontal measurements.",
                }
            )
            score -= 10

    if pitch_deg is not None:
        abs_pitch = abs(float(pitch_deg))
        if abs_pitch > 10.0:
            errors.append(
                {
                    "code": "EXCESSIVE_PITCH",
                    "message": f"|pitch_deg| is {round(abs_pitch, 2)} deg (exceeds 10.0 deg limit).",
                    "fix": "Raise or lower the camera to eye level until |pitch| <= 5 deg.",
                }
            )
            score -= 20
        elif abs_pitch > 5.0:
            warnings.append(
                {
                    "code": "SLIGHT_PITCH",
                    "message": f"|pitch_deg| is {round(abs_pitch, 2)} deg (ideal <= 5.0 deg).",
                    "fix": "Hold the lens closer to eye level to reduce vertical perspective shift.",
                }
            )
            score -= 8

    if roll_deg is not None:
        abs_roll = abs(float(roll_deg))
        if abs_roll > 12.0:
            errors.append(
                {
                    "code": "EXCESSIVE_ROLL",
                    "message": f"|roll_deg| is {round(abs_roll, 2)} deg (exceeds 12.0 deg limit).",
                    "fix": "Level your head and camera horizon until |roll| <= 5 deg.",
                }
            )
            score -= 15
        elif abs_roll > 5.0:
            warnings.append(
                {
                    "code": "SLIGHT_ROLL",
                    "message": f"|roll_deg| is {round(abs_roll, 2)} deg (ideal <= 5.0 deg).",
                    "fix": "Slightly straighten your head so both eyes sit on a horizontal line.",
                }
            )
            score -= 6

    if sharpness_score is not None:
        sharp = float(sharpness_score)
        if sharp < 35.0:
            errors.append(
                {
                    "code": "LOW_SHARPNESS",
                    "message": f"sharpness_score is {round(sharp, 2)} (minimum 35).",
                    "fix": "Brace your hands or use a timer and tap to focus on the eyes.",
                }
            )
            score -= 25
        elif sharp < 55.0:
            warnings.append(
                {
                    "code": "SOFT_FOCUS",
                    "message": f"sharpness_score is {round(sharp, 2)} (recommended >= 55).",
                    "fix": "Improve light or hold steadier for crisper edge detail.",
                }
            )
            score -= 10

    if exposure_mean is not None:
        exp = float(exposure_mean)
        if exp < 50.0:
            errors.append(
                {
                    "code": "UNDEREXPOSED",
                    "message": f"exposure_mean is {round(exp, 2)} (minimum 50).",
                    "fix": "Face a soft window or diffused front light source to lift shadow detail.",
                }
            )
            score -= 20
        elif exp > 220.0:
            errors.append(
                {
                    "code": "OVEREXPOSED",
                    "message": f"exposure_mean is {round(exp, 2)} (maximum 220).",
                    "fix": "Step out of direct glare and lower exposure compensation.",
                }
            )
            score -= 20
        elif exp < 75.0:
            warnings.append(
                {
                    "code": "SLIGHTLY_DARK",
                    "message": f"exposure_mean is {round(exp, 2)} (ideal 75 to 200).",
                    "fix": "Move closer to even front lighting so facial contours read clearly.",
                }
            )
            score -= 8
        elif exp > 200.0:
            warnings.append(
                {
                    "code": "SLIGHTLY_BRIGHT",
                    "message": f"exposure_mean is {round(exp, 2)} (ideal 75 to 200).",
                    "fix": "Reduce highlight intensity to avoid washing out nose and cheek boundaries.",
                }
            )
            score -= 8

    if saturated_pct is not None:
        sat = float(saturated_pct)
        if sat > 30.0:
            errors.append(
                {
                    "code": "SEVERE_CLIPPING",
                    "message": f"saturated_pct is {round(sat, 2)}% (maximum 30%).",
                    "fix": "Eliminate harsh backlighting or specular glare and re-expose for skin tones.",
                }
            )
            score -= 20
        elif sat > 15.0:
            warnings.append(
                {
                    "code": "MODERATE_CLIPPING",
                    "message": f"saturated_pct is {round(sat, 2)}% (recommended <= 15%).",
                    "fix": "Diffuse bright light sources to keep highlights within range.",
                }
            )
            score -= 8

    if face_area_ratio is not None:
        ratio = float(face_area_ratio)
        if ratio < 0.08:
            errors.append(
                {
                    "code": "FACE_TOO_SMALL",
                    "message": f"face_area_ratio is {round(ratio, 4)} (minimum 0.08).",
                    "fix": "Move the camera closer (around arm's length) so the face fills 14% to 65% of the frame.",
                }
            )
            score -= 25
        elif ratio > 0.75:
            errors.append(
                {
                    "code": "FACE_TOO_CLOSE",
                    "message": f"face_area_ratio is {round(ratio, 4)} (maximum 0.75).",
                    "fix": "Step back slightly to avoid wide-angle distortion and tight cropping.",
                }
            )
            score -= 20
        elif ratio < 0.14:
            warnings.append(
                {
                    "code": "FACE_FAR",
                    "message": f"face_area_ratio is {round(ratio, 4)} (ideal 0.14 to 0.65).",
                    "fix": "Move slightly closer for higher pixel density across facial features.",
                }
            )
            score -= 8
        elif ratio > 0.65:
            warnings.append(
                {
                    "code": "FACE_TIGHT",
                    "message": f"face_area_ratio is {round(ratio, 4)} (ideal 0.14 to 0.65).",
                    "fix": "Step back a bit to leave clean margin around the forehead and chin.",
                }
            )
            score -= 8

    score = max(0, min(100, score))
    if errors:
        status = "reject"
    elif warnings:
        status = "warn"
    else:
        status = "pass"

    metrics: dict[str, Any] = {
        "width": width,
        "height": height,
        "short_side": short_side,
        "aspect_ratio": aspect_ratio,
        "format": header_info["format"] if header_info else None,
        "file_bytes": header_info["file_bytes"] if header_info else None,
        "yaw_deg": yaw_deg,
        "pitch_deg": pitch_deg,
        "roll_deg": roll_deg,
        "sharpness_score": sharpness_score,
        "exposure_mean": exposure_mean,
        "saturated_pct": saturated_pct,
        "face_area_ratio": face_area_ratio,
    }

    return {
        "status": status,
        "readiness_score": score,
        "metrics": metrics,
        "errors": errors,
        "warnings": warnings,
    }


def _parse_point(name: str, raw: PointInput) -> tuple[float, float]:
    if isinstance(raw, Mapping):
        if "x" not in raw or "y" not in raw:
            raise ValueError(f"INVALID_LANDMARK: Landmark '{name}' dict must contain 'x' and 'y'.")
        x, y = float(raw["x"]), float(raw["y"])
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) == 2:
        x, y = float(raw[0]), float(raw[1])
    else:
        raise ValueError(
            f"INVALID_LANDMARK: Landmark '{name}' must be [x, y] or {{'x': x, 'y': y}}."
        )
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"INVALID_LANDMARK: Landmark '{name}' has non-finite coordinates.")
    return x, y


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _midpoint(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)


def compute_facial_proportions(
    landmarks: Mapping[str, PointInput],
) -> dict[str, Any]:
    """Compute roll-normalized 2D frontal facial proportions from landmark coordinates.

    All points are orthogonally rotated around the eye-line midpoint so the inter-eye
    axis is horizontal, removing mild camera/head roll before computing ratios.
    """
    missing = [name for name in REQUIRED_LANDMARKS if name not in landmarks]
    if missing:
        raise ValueError(f"MISSING_LANDMARKS: Missing required landmarks: {', '.join(missing)}")

    parsed: dict[str, tuple[float, float]] = {
        name: _parse_point(name, landmarks[name]) for name in REQUIRED_LANDMARKS
    }
    if "lip_center" in landmarks and landmarks["lip_center"] is not None:
        parsed["lip_center"] = _parse_point("lip_center", landmarks["lip_center"])

    left_eye_center = _midpoint(parsed["left_eye_outer"], parsed["left_eye_inner"])
    right_eye_center = _midpoint(parsed["right_eye_outer"], parsed["right_eye_inner"])
    eye_mid = _midpoint(left_eye_center, right_eye_center)

    dx = right_eye_center[0] - left_eye_center[0]
    dy = right_eye_center[1] - left_eye_center[1]
    if math.hypot(dx, dy) == 0.0:
        raise ValueError("DEGENERATE_LANDMARKS: Left and right eye centers coincide.")

    roll_rad = math.atan2(dy, dx)
    cos_t = math.cos(-roll_rad)
    sin_t = math.sin(-roll_rad)

    def rotate(pt: tuple[float, float]) -> tuple[float, float]:
        tx = pt[0] - eye_mid[0]
        ty = pt[1] - eye_mid[1]
        return (tx * cos_t - ty * sin_t, tx * sin_t + ty * cos_t)

    norm: dict[str, tuple[float, float]] = {k: rotate(v) for k, v in parsed.items()}
    norm_left_eye_center = rotate(left_eye_center)
    norm_right_eye_center = rotate(right_eye_center)

    nose_width = _dist(norm["nose_left"], norm["nose_right"])
    if nose_width == 0.0:
        raise ValueError("DEGENERATE_LANDMARKS: nose_width must be greater than zero.")

    mouth_width = _dist(norm["mouth_left"], norm["mouth_right"])
    interocular_dist = _dist(norm_left_eye_center, norm_right_eye_center)

    face_width = abs(norm["right_cheek"][0] - norm["left_cheek"][0])
    if face_width == 0.0:
        raise ValueError("DEGENERATE_LANDMARKS: face_width must be greater than zero.")

    face_height = abs(norm["chin_bottom"][1] - norm["forehead_top"][1])

    upper_raw = abs(norm["brow_center"][1] - norm["forehead_top"][1])
    middle_raw = abs(norm["nose_base"][1] - norm["brow_center"][1])
    lower_raw = abs(norm["chin_bottom"][1] - norm["nose_base"][1])
    thirds_total = upper_raw + middle_raw + lower_raw
    if thirds_total == 0.0:
        raise ValueError("DEGENERATE_LANDMARKS: Facial thirds height sum must be greater than zero.")

    upper_pct = round((upper_raw / thirds_total) * 100.0, 2)
    middle_pct = round((middle_raw / thirds_total) * 100.0, 2)
    lower_pct = round(100.0 - upper_pct - middle_pct, 2)
    max_deviation_pp = round(
        max(abs(upper_pct - 33.33), abs(middle_pct - 33.33), abs(lower_pct - 33.33)),
        2,
    )

    lower_third_lip_ratio: float | None = None
    if "lip_center" in norm:
        nose_to_lip = abs(norm["lip_center"][1] - norm["nose_base"][1])
        if nose_to_lip == 0.0:
            raise ValueError("DEGENERATE_LANDMARKS: nose_base to lip_center vertical span is zero.")
        chin_to_lip = abs(norm["chin_bottom"][1] - norm["lip_center"][1])
        lower_third_lip_ratio = round(chin_to_lip / nose_to_lip, 4)

    pair_errors: list[float] = []
    for left_key, right_key in SYMMETRY_PAIRS:
        left_pt = norm[left_key]
        right_pt = norm[right_key]
        horiz_err = abs(abs(left_pt[0]) - abs(right_pt[0])) / face_width
        vert_err = abs(left_pt[1] - right_pt[1]) / face_width
        pair_errors.append(horiz_err + vert_err)

    mean_pair_err = sum(pair_errors) / len(pair_errors)
    symmetry_score = round(max(0.0, min(100.0, 100.0 * (1.0 - mean_pair_err * 4.0))), 2)

    return {
        "mouth_to_nose_width_ratio": round(mouth_width / nose_width, 4),
        "interocular_to_nose_width_ratio": round(interocular_dist / nose_width, 4),
        "visible_face_height_to_width_ratio": round(face_height / face_width, 4),
        "facial_thirds_pct": {
            "upper": upper_pct,
            "middle": middle_pct,
            "lower": lower_pct,
            "max_deviation_pp": max_deviation_pp,
        },
        "lower_third_lip_ratio": lower_third_lip_ratio,
        "bilateral_symmetry_score": symmetry_score,
        "roll_correction_deg": round(math.degrees(roll_rad), 4),
        "notes": {
            "alignment": "All points orthogonally rotated to align the inter-eye axis horizontally.",
            "scope": "2D frontal geometry only; raw proportions depend on camera distance and expression.",
        },
    }


def _extract_condition(record: Mapping[str, Any], key: str) -> float | None:
    if key in record and record[key] is not None:
        return float(record[key])
    for section in ("pose", "quality", "metrics"):
        nested = record.get(section)
        if isinstance(nested, Mapping) and key in nested and nested[key] is not None:
            return float(nested[key])
    return None


def _delta_entry(baseline_val: float | None, followup_val: float | None) -> dict[str, float | None]:
    if baseline_val is None or followup_val is None:
        return {"baseline": baseline_val, "followup": followup_val, "delta": None, "relative_change_pct": None}
    delta = round(followup_val - baseline_val, 4)
    rel = round(((followup_val - baseline_val) / baseline_val) * 100.0, 2) if baseline_val != 0 else None
    return {
        "baseline": round(baseline_val, 4),
        "followup": round(followup_val, 4),
        "delta": delta,
        "relative_change_pct": rel,
    }


def compare_progress_photos(
    baseline: Mapping[str, Any],
    followup: Mapping[str, Any],
) -> dict[str, Any]:
    """Check capture comparability and compare optional 2D proportions between two photos."""
    yaw_b = _extract_condition(baseline, "yaw_deg")
    yaw_f = _extract_condition(followup, "yaw_deg")
    pitch_b = _extract_condition(baseline, "pitch_deg")
    pitch_f = _extract_condition(followup, "pitch_deg")
    area_b = _extract_condition(baseline, "face_area_ratio")
    area_f = _extract_condition(followup, "face_area_ratio")
    exp_b = _extract_condition(baseline, "exposure_mean")
    exp_f = _extract_condition(followup, "exposure_mean")

    incomparability_reasons: list[str] = []

    yaw_delta = round(yaw_f - yaw_b, 4) if yaw_b is not None and yaw_f is not None else None
    if yaw_delta is not None and abs(yaw_delta) > 3.0:
        incomparability_reasons.append(
            f"yaw_delta is {yaw_delta} deg (|delta| exceeds 3.0 deg threshold)."
        )

    pitch_delta = round(pitch_f - pitch_b, 4) if pitch_b is not None and pitch_f is not None else None
    if pitch_delta is not None and abs(pitch_delta) > 4.0:
        incomparability_reasons.append(
            f"pitch_delta is {pitch_delta} deg (|delta| exceeds 4.0 deg threshold)."
        )

    area_delta = round(area_f - area_b, 4) if area_b is not None and area_f is not None else None
    if area_delta is not None and abs(area_delta) > 0.08:
        incomparability_reasons.append(
            f"face_area_ratio_delta is {area_delta} (|delta| exceeds 0.08 threshold)."
        )

    exp_delta = round(exp_f - exp_b, 4) if exp_b is not None and exp_f is not None else None
    if exp_delta is not None and abs(exp_delta) > 45.0:
        incomparability_reasons.append(
            f"exposure_mean_delta is {exp_delta} (|delta| exceeds 45.0 threshold)."
        )

    comparable = len(incomparability_reasons) == 0

    baseline_props: dict[str, Any] | None = None
    followup_props: dict[str, Any] | None = None
    proportion_deltas: dict[str, Any] | None = None

    if baseline.get("landmarks") is not None and followup.get("landmarks") is not None:
        baseline_props = compute_facial_proportions(baseline["landmarks"])
        followup_props = compute_facial_proportions(followup["landmarks"])
        proportion_deltas = {
            "mouth_to_nose_width_ratio": _delta_entry(
                baseline_props["mouth_to_nose_width_ratio"],
                followup_props["mouth_to_nose_width_ratio"],
            ),
            "interocular_to_nose_width_ratio": _delta_entry(
                baseline_props["interocular_to_nose_width_ratio"],
                followup_props["interocular_to_nose_width_ratio"],
            ),
            "visible_face_height_to_width_ratio": _delta_entry(
                baseline_props["visible_face_height_to_width_ratio"],
                followup_props["visible_face_height_to_width_ratio"],
            ),
            "bilateral_symmetry_score": _delta_entry(
                baseline_props["bilateral_symmetry_score"],
                followup_props["bilateral_symmetry_score"],
            ),
            "facial_thirds_upper_pct": _delta_entry(
                baseline_props["facial_thirds_pct"]["upper"],
                followup_props["facial_thirds_pct"]["upper"],
            ),
            "facial_thirds_middle_pct": _delta_entry(
                baseline_props["facial_thirds_pct"]["middle"],
                followup_props["facial_thirds_pct"]["middle"],
            ),
            "facial_thirds_lower_pct": _delta_entry(
                baseline_props["facial_thirds_pct"]["lower"],
                followup_props["facial_thirds_pct"]["lower"],
            ),
            "lower_third_lip_ratio": _delta_entry(
                baseline_props["lower_third_lip_ratio"],
                followup_props["lower_third_lip_ratio"],
            ),
        }

    return {
        "comparable": comparable,
        "incomparability_reasons": incomparability_reasons,
        "condition_deltas": {
            "yaw_delta_deg": yaw_delta,
            "pitch_delta_deg": pitch_delta,
            "face_area_ratio_delta": area_delta,
            "exposure_mean_delta": exp_delta,
        },
        "baseline_proportions": baseline_props,
        "followup_proportions": followup_props,
        "proportion_deltas": proportion_deltas,
    }
