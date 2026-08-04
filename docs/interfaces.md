# Stage 1 Common Interfaces v0.1

Pipeline modules exchange the shared dataclasses in `agent/schemas.py`.
Module-specific types may remain internal, but every module must convert its
output to these contracts before passing data to another module.

## ParsedCommand

| Field | Type | Meaning |
|---|---|---|
| `raw_command` | `str` | Original command text |
| `target` | `str` | Object requested by the user |
| `landmark` | optional `str` | Referenced landmark |
| `relation` | optional `str` | Spatial relation to the landmark |
| `situation` | optional `str` | Situation constraint |
| `attributes` | `dict[str, Any]` | Additional parser attributes |

The parser uses `target`. Result Builder converts it to the final
`target_type` field.

## Detection

| Field | Type | Meaning |
|---|---|---|
| `label` | `str` | Detected class |
| `confidence` | `float` | Score from 0 to 1 |
| `bbox` | `(x1, y1, x2, y2)` | Pixel bounding box |
| `representative_pixel` | optional `(x, y)` | Representative image pixel |
| `camera_id` | `str` | Camera/source identifier |
| `near_landmark` | optional `str` | Nearby landmark supplied by another module |
| `situation` | optional `str` | Situation information supplied by another module |
| `attributes` | `dict[str, Any]` | Confirmed cross-module extensions |

If `representative_pixel` is omitted, the schema uses the bottom centre of the
bounding box:

```python
x = (x1 + x2) / 2
y = y2
```

## DetectionBatch

| Field | Type | Meaning |
|---|---|---|
| `camera_id` | `str` | Camera/source identifier |
| `image_width` | optional `int` | Original image width |
| `image_height` | optional `int` | Original image height |
| `detections` | `Sequence[Detection]` | Zero or more common detections |

Vision Detector returns this common type. Target Selector consumes
`DetectionBatch.detections`. Every detection in a batch uses the same
`camera_id` as the batch.

## SelectedTarget

| Field | Type | Meaning |
|---|---|---|
| `detection` | `Detection` | Original common detection |
| `representative_pixel` | `(x, y)` | Pixel used by Coordinate Transformer |
| `selection_score` | `float` | Target-selection score |
| `match_reason` | `str` | Human-readable selection reason |
| `landmark` | optional `str` | Matched landmark |
| `relation` | optional `str` | Matched relation |
| `situation` | optional `str` | Matched situation |

Coordinate Transformer initially receives `camera_id` and
`representative_pixel`. Camera parameters, world-coordinate output, anchor
calculation, and failure handling remain deferred to v0.2.

## Vision Detector adapter

`YOLOEVisionDetector.detect(image_path, source_id=None, timestamp_sec=None)`
returns the shared `agent.schemas.DetectionBatch`. The Vision-local `source_id`
is mapped to the common `camera_id`.

`YOLOEVisionDetector.detect_local(...)` is available for Vision diagnostics and
returns `agent.vision_detector.types.DetectionBatch`. Its `model_name`,
`inference_ms`, `timestamp_sec`, `prompt`, and `mask_rle` values remain local;
they are not copied into common `attributes` until the team defines that
mapping.

The detector does not call an external API and requires all model assets to
exist under `models/`.
