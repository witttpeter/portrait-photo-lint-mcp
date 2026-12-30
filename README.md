# portrait-photo-lint-mcp

<!-- mcp-name: io.github.witttpeter/portrait-photo-lint-mcp -->

[![portrait-photo-lint-mcp MCP server](https://glama.ai/mcp/servers/witttpeter/portrait-photo-lint-mcp/badges/score.svg)](https://glama.ai/mcp/servers/witttpeter/portrait-photo-lint-mcp)

Local, zero-network, zero-API-key MCP stdio server for portrait photo capture linting, deterministic 2D facial proportion geometry, and progress-photo comparability checks.

Runs purely on Python's standard library plus `mcp`, with no native image-processing dependencies and no outbound network requests.

## Glama MCP Listing

You can inspect tool schemas, quality ratings, and try `portrait-photo-lint-mcp` via the [Glama MCP server listing](https://glama.ai/mcp/servers/witttpeter/portrait-photo-lint-mcp) and [MCP Inspector](https://glama.ai/mcp/inspector) before installing locally.

## Included Tools

| Tool | Purpose |
| --- | --- |
| `lint_portrait_photo_spec` | Parses PNG/JPEG headers from a local path (optional) and evaluates resolution, pose (`yaw`, `pitch`, `roll`), sharpness, exposure, highlight clipping, and face area ratio against deterministic thresholds. |
| `compute_facial_proportions` | Rotates 2D frontal landmarks to align the inter-eye axis horizontally and computes mouth/nose ratio, interocular/nose ratio, visible height/width ratio, facial thirds percentages, optional lip ratio, and bilateral symmetry score (0-100). |
| `compare_progress_photos` | Gates comparability between two progress photos on pose, framing, and exposure deltas, then reports proportion deltas when both inputs include landmarks. |

## Installation

```bash
pip install portrait-photo-lint-mcp
```

From a local checkout:

```bash
pip install -e .
```

## MCP Client Configuration

Add the server to Claude Desktop, Cursor, or VS Code MCP settings:

```json
{
  "mcpServers": {
    "portrait-photo-lint-mcp": {
      "command": "portrait-photo-lint-mcp",
      "args": []
    }
  }
}
```

## Example Input and Deterministic Output

Example `lint_portrait_photo_spec` call:

```json
{
  "width": 1080,
  "height": 1350,
  "yaw_deg": 8.5,
  "pitch_deg": 1.0,
  "roll_deg": 0.5,
  "sharpness_score": 78,
  "exposure_mean": 132,
  "saturated_pct": 2.0,
  "face_area_ratio": 0.34
}
```

Example output:

```json
{
  "status": "reject",
  "readiness_score": 70,
  "metrics": {
    "width": 1080,
    "height": 1350,
    "short_side": 1080,
    "aspect_ratio": 0.8,
    "format": null,
    "file_bytes": null,
    "yaw_deg": 8.5,
    "pitch_deg": 1.0,
    "roll_deg": 0.5,
    "sharpness_score": 78,
    "exposure_mean": 132,
    "saturated_pct": 2.0,
    "face_area_ratio": 0.34
  },
  "errors": [
    {
      "code": "EXCESSIVE_YAW",
      "message": "|yaw_deg| is 8.5 deg (exceeds 6.0 deg limit).",
      "fix": "Turn your head directly toward the camera until |yaw| <= 2 deg; yaw above 6 deg distorts frontal symmetry."
    }
  ],
  "warnings": []
}
```

## Local Linting vs. Looksmax Scale Web Analyzer

`portrait-photo-lint-mcp` handles deterministic pre-flight validation and 2D landmark math inside your local agent workflow. When you need automated landmark detection directly from a photo, [Looksmax Scale](https://looksmaxscale.com/) runs 478-point MediaPipe facial geometry analysis calibrated against 200,000+ anonymized scans. The free scan runs in your browser.

- Homepage: https://looksmaxscale.com/
- Directory Listing: [There's An AI For That](https://theresanaiforthat.com/ai/looksmax-scale/)
- Documentation (`llms.txt`): https://looksmaxscale.com/llms.txt
- Privacy Policy: https://looksmaxscale.com/privacy-policy
- Contact: hello@looksmaxscale.com

## License

MIT — Copyright (c) 2026 witte / witttpeter
