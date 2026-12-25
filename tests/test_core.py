"""Unit and compliance tests for portrait-photo-lint-mcp."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import pytest

from portrait_photo_lint_mcp import (
    __version__,
    compare_progress_photos,
    compute_facial_proportions,
    inspect_image_header,
    lint_portrait_photo_spec,
)
from portrait_photo_lint_mcp import server

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_png_bytes(width: int, height: int) -> bytes:
    """Build a minimal valid PNG header containing an IHDR chunk."""
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    return signature + ihdr_chunk


def _make_jpeg_bytes(width: int, height: int) -> bytes:
    """Build a minimal valid JPEG stream containing a SOF0 frame header."""
    soi = b"\xff\xd8"
    # APP0 marker segment (length 16)
    app0_body = b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    app0 = b"\xff\xe0" + struct.pack(">H", len(app0_body) + 2) + app0_body
    # SOF0 marker segment (baseline DCT, 3 components)
    sof0_body = struct.pack(">BHHB", 8, height, width, 3) + (b"\x01\x11\x00" * 3)
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_body) + 2) + sof0_body
    eoi = b"\xff\xd9"
    return soi + app0 + sof0 + eoi


def _symmetric_landmarks() -> dict[str, list[float]]:
    """Return an ideally symmetric 2D frontal landmark set."""
    return {
        "left_eye_outer": [70.0, 100.0],
        "left_eye_inner": [90.0, 100.0],
        "right_eye_inner": [110.0, 100.0],
        "right_eye_outer": [130.0, 100.0],
        "forehead_top": [100.0, 40.0],
        "brow_center": [100.0, 80.0],
        "nose_base": [100.0, 120.0],
        "chin_bottom": [100.0, 160.0],
        "left_cheek": [60.0, 115.0],
        "right_cheek": [140.0, 115.0],
        "nose_left": [90.0, 120.0],
        "nose_right": [110.0, 120.0],
        "mouth_left": [84.0, 140.0],
        "mouth_right": [116.0, 140.0],
        "lip_center": [100.0, 136.0],
    }


def _rotate_landmarks(
    landmarks: dict[str, list[float]],
    angle_deg: float,
    pivot: tuple[float, float] = (100.0, 100.0),
) -> dict[str, list[float]]:
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    rotated: dict[str, list[float]] = {}
    for key, (x, y) in landmarks.items():
        dx = x - pivot[0]
        dy = y - pivot[1]
        rotated[key] = [
            pivot[0] + dx * cos_a - dy * sin_a,
            pivot[1] + dx * sin_a + dy * cos_a,
        ]
    return rotated


def test_version_exported() -> None:
    assert __version__ == "0.1.1"


def test_inspect_png_header_and_lint(tmp_path: Path) -> None:
    img = tmp_path / "sample.png"
    img.write_bytes(_make_png_bytes(800, 1000))

    header = inspect_image_header(str(img))
    assert header["format"] == "png"
    assert header["width"] == 800
    assert header["height"] == 1000
    assert header["aspect_ratio"] == 0.8
    assert header["file_bytes"] == len(img.read_bytes())

    lint = lint_portrait_photo_spec(image_path=str(img))
    assert lint["status"] == "pass"
    assert lint["readiness_score"] == 100
    assert lint["metrics"]["format"] == "png"
    assert lint["metrics"]["width"] == 800


def test_inspect_jpeg_sof0_header_and_lint(tmp_path: Path) -> None:
    img = tmp_path / "sample.jpg"
    img.write_bytes(_make_jpeg_bytes(1080, 1350))

    header = inspect_image_header(str(img))
    assert header["format"] == "jpeg"
    assert header["width"] == 1080
    assert header["height"] == 1350
    assert header["aspect_ratio"] == 0.8

    lint = lint_portrait_photo_spec(image_path=str(img))
    assert lint["status"] == "pass"
    assert lint["readiness_score"] == 100
    assert lint["metrics"]["format"] == "jpeg"


def test_inspect_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError, match="IMAGE_NOT_FOUND"):
        inspect_image_header("/nonexistent/portrait-missing-file.png")


def test_inspect_invalid_format_raises(tmp_path: Path) -> None:
    bad = tmp_path / "not_an_image.txt"
    bad.write_bytes(b"plain text content")
    with pytest.raises(ValueError, match="UNSUPPORTED_FORMAT"):
        inspect_image_header(str(bad))


def test_inspect_empty_file_raises(tmp_path: Path) -> None:
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="IMAGE_EMPTY"):
        inspect_image_header(str(empty))


def test_lint_ideal_frontal_passes() -> None:
    result = lint_portrait_photo_spec(
        width=1000,
        height=1250,
        yaw_deg=1.0,
        pitch_deg=-2.0,
        roll_deg=1.5,
        sharpness_score=82.0,
        exposure_mean=135.0,
        saturated_pct=2.0,
        face_area_ratio=0.35,
    )
    assert result["status"] == "pass"
    assert result["readiness_score"] == 100
    assert result["errors"] == []
    assert result["warnings"] == []


def test_lint_excessive_yaw_rejects_with_fix() -> None:
    result = lint_portrait_photo_spec(width=1000, height=1200, yaw_deg=8.5)
    assert result["status"] == "reject"
    codes = [e["code"] for e in result["errors"]]
    assert "EXCESSIVE_YAW" in codes
    yaw_err = next(e for e in result["errors"] if e["code"] == "EXCESSIVE_YAW")
    assert "fix" in yaw_err and "yaw" in yaw_err["fix"].lower()


def test_lint_blur_dark_and_small_face_reject() -> None:
    result = lint_portrait_photo_spec(
        width=280,
        height=400,
        sharpness_score=20.0,
        exposure_mean=30.0,
        saturated_pct=35.0,
        face_area_ratio=0.05,
    )
    assert result["status"] == "reject"
    codes = {e["code"] for e in result["errors"]}
    assert {
        "LOW_RESOLUTION",
        "LOW_SHARPNESS",
        "UNDEREXPOSED",
        "SEVERE_CLIPPING",
        "FACE_TOO_SMALL",
    }.issubset(codes)
    assert result["readiness_score"] == 0


def test_compute_facial_proportions_symmetric() -> None:
    result = compute_facial_proportions(_symmetric_landmarks())
    assert result["bilateral_symmetry_score"] == 100.0
    thirds = result["facial_thirds_pct"]
    assert round(thirds["upper"] + thirds["middle"] + thirds["lower"], 2) == 100.0
    assert result["mouth_to_nose_width_ratio"] == round(32.0 / 20.0, 4)
    assert result["interocular_to_nose_width_ratio"] == round(40.0 / 20.0, 4)
    assert result["visible_face_height_to_width_ratio"] == round(120.0 / 80.0, 4)
    assert result["lower_third_lip_ratio"] == round(24.0 / 16.0, 4)
    assert result["roll_correction_deg"] == 0.0


def test_compute_facial_proportions_rotation_invariance() -> None:
    base = compute_facial_proportions(_symmetric_landmarks())
    rotated = compute_facial_proportions(_rotate_landmarks(_symmetric_landmarks(), 10.0))

    assert abs(rotated["roll_correction_deg"] - 10.0) < 1e-2
    for key in (
        "mouth_to_nose_width_ratio",
        "interocular_to_nose_width_ratio",
        "visible_face_height_to_width_ratio",
        "lower_third_lip_ratio",
        "bilateral_symmetry_score",
    ):
        assert abs(rotated[key] - base[key]) < 1e-3

    for part in ("upper", "middle", "lower", "max_deviation_pp"):
        assert abs(rotated["facial_thirds_pct"][part] - base["facial_thirds_pct"][part]) < 1e-3


def test_compute_facial_proportions_missing_landmark_raises() -> None:
    incomplete = _symmetric_landmarks()
    incomplete.pop("nose_base")
    with pytest.raises(ValueError, match="nose_base"):
        compute_facial_proportions(incomplete)


def test_deterministic_json_output() -> None:
    lm = _rotate_landmarks(_symmetric_landmarks(), 4.5)
    first = json.dumps(compute_facial_proportions(lm), sort_keys=True)
    second = json.dumps(compute_facial_proportions(lm), sort_keys=True)
    assert first == second


def test_compare_progress_photos_comparable_and_deltas() -> None:
    base_lm = _symmetric_landmarks()
    follow_lm = _symmetric_landmarks()
    follow_lm["mouth_left"] = [82.0, 140.0]
    follow_lm["mouth_right"] = [118.0, 140.0]

    result = compare_progress_photos(
        {
            "pose": {"yaw_deg": 0.5, "pitch_deg": 1.0},
            "quality": {"face_area_ratio": 0.32, "exposure_mean": 130.0},
            "landmarks": base_lm,
        },
        {
            "pose": {"yaw_deg": 1.5, "pitch_deg": 0.5},
            "quality": {"face_area_ratio": 0.34, "exposure_mean": 140.0},
            "landmarks": follow_lm,
        },
    )
    assert result["comparable"] is True
    assert result["incomparability_reasons"] == []
    delta = result["proportion_deltas"]["mouth_to_nose_width_ratio"]["delta"]
    assert delta == round((36.0 / 20.0) - (32.0 / 20.0), 4)


def test_compare_progress_photos_incomparable_yaw() -> None:
    result = compare_progress_photos(
        {"yaw_deg": 0.0, "pitch_deg": 0.0, "face_area_ratio": 0.30, "exposure_mean": 120.0},
        {"yaw_deg": 5.0, "pitch_deg": 0.0, "face_area_ratio": 0.30, "exposure_mean": 120.0},
    )
    assert result["comparable"] is False
    assert any("yaw_delta" in reason for reason in result["incomparability_reasons"])


def test_mcp_server_tools_return_valid_json() -> None:
    lint_json = server.lint_portrait_photo_spec(width=900, height=1200, yaw_deg=0.5)
    lint_data = json.loads(lint_json)
    assert lint_data["status"] == "pass"

    prop_json = server.compute_facial_proportions(_symmetric_landmarks())
    prop_data = json.loads(prop_json)
    assert prop_data["bilateral_symmetry_score"] == 100.0

    cmp_json = server.compare_progress_photos(
        {"yaw_deg": 0.0, "exposure_mean": 120.0},
        {"yaw_deg": 1.0, "exposure_mean": 125.0},
    )
    cmp_data = json.loads(cmp_json)
    assert cmp_data["comparable"] is True


def test_compliance_forbidden_terms_absent() -> None:
    # Assemble forbidden tokens dynamically so this test file itself stays clean.
    forbidden_identity = [
        "".join(["witt", "zc"]),
        "".join(["witte", "zc"]),
        "".join(["peter", "nil", "91"]),
        "".join(["visual", "craft-lab"]),
        "".join(["frame", "kit-lab"]),
        "".join(["metric", "grid-lab"]),
        "".join(["wz", "zhang"]),
        "".join(["zhong", "chang"]),
    ]
    forbidden_brand = [
        " ".join(["gonial", "angle"]),
        "".join(["ff", "hq"]),
        " ".join(["never", "uploaded"]),
        " ".join(["never", "leaves"]),
        " ".join(["nothing", "uploaded"]),
        " ".join(["no", "server"]),
        " ".join(["no", "api", "provider"]),
        " ".join(["always", "free"]),
        " ".join(["free", "forever"]),
        " ".join(["unlimited", "free"]),
        " ".join(["no", "sign-up"]),
        " ".join(["no", "account"]),
        " ".join(["no", "login"]),
        " ".join(["no", "registration"]),
        "".join(["mew", "ing"]),
    ]

    targets = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "src").rglob("*.py"))]
    assert targets, "Expected README.md and source files to scan."

    violations: list[str] = []
    for path in targets:
        content = path.read_text(encoding="utf-8").lower()
        for token in (*forbidden_identity, *forbidden_brand):
            if token in content:
                violations.append(f"{path.relative_to(REPO_ROOT)}: {token}")

    assert violations == [], f"Forbidden terms detected: {violations}"
