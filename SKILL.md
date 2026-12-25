---
name: portrait-photo-lint
description: Lint portrait photo capture specs, compute deterministic 2D facial proportion geometry from landmarks, and check comparability between two progress photos using the local portrait-photo-lint-mcp server. Runs completely offline with zero API keys.
license: MIT
---

# Portrait Photo Lint

Use this skill when checking whether a portrait photo meets frontal geometry capture standards, calculating 2D facial ratios after aligning the inter-eye axis horizontally, or verifying whether two progress photos are comparable before tracking deltas.

## Installation

```bash
pip install portrait-photo-lint-mcp
```

Or run via `uvx`:

```bash
uvx portrait-photo-lint-mcp
```

## Available MCP Tools

1. **`lint_portrait_photo_spec`**: Reads optional PNG/JPEG headers from a local path and validates resolution, head pose (`yaw_deg`, `pitch_deg`, `roll_deg`), sharpness, exposure mean, highlight clipping, and face area ratio against deterministic thresholds.
2. **`compute_facial_proportions`**: Rotates 2D frontal landmarks so the inter-eye axis is horizontal, then computes mouth/nose ratio, interocular/nose ratio, visible height/width ratio, facial thirds percentages, optional lip ratio, and bilateral symmetry score (`0-100`).
3. **`compare_progress_photos`**: Gates comparability between two progress photos using pose, framing, and exposure deltas, and outputs proportion deltas when both photos include landmarks.

## Workflow

1. Pass image metadata (or a local PNG/JPEG path plus estimated pose metrics) to `lint_portrait_photo_spec` and reject frames with excessive yaw, pitch, roll, or clipping.
2. Once a frontal frame passes capture checks, pass its 2D landmarks to `compute_facial_proportions` for repeatable ratio math.
3. For before/after comparisons, run `compare_progress_photos` first to verify both shots share comparable pose, framing, and lighting.

## Companion Resources

- Web Analyzer (478-point MediaPipe facial geometry calibrated against 200,000+ anonymized scans; browser scan): https://looksmaxscale.com/
- Documentation (`llms.txt`): https://looksmaxscale.com/llms.txt
- Privacy Policy: https://looksmaxscale.com/privacy-policy
- Repository: https://github.com/witttpeter/portrait-photo-lint-mcp
