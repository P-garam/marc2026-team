# Module Interfaces

## Vision detector input

`YOLOEVisionDetector.detect(image_path, source_id=None, timestamp_sec=None)`
accepts one stored image path and returns a `DetectionBatch`. The adapter does
not call an external API and requires all model assets to exist under `models/`.

For this vision-only implementation, `Detection` and `DetectionBatch` live in
`agent.vision_detector.types`. The shared `agent/schemas.py` remains unchanged
until the team agrees on pipeline-wide contracts.

## Detection

| Field | Type | Meaning |
|---|---|---|
| `label` | `str` | Detected class/prompt |
| `confidence` | `float` | Score from 0 to 1 |
| `bbox` | `[x1, y1, x2, y2]` | Pixel bounding box |
| `representative_pixel` | `[x, y]` | Bottom-centre pixel, default `((x1+x2)/2, y2)` |
| `prompt` | optional `str` | Original query text when it differs from `label` |
| `mask_rle` | optional object | Reserved for compact segmentation output |

`score` and `bbox_xyxy` are read-only compatibility aliases for the earlier
benchmark format. New integrations should use `confidence` and `bbox`.

## DetectionBatch

| Field | Type | Meaning |
|---|---|---|
| `source_id` | `str` | Stored file or CCTV source identifier |
| `image_width`, `image_height` | `int` | Original image dimensions |
| `detections` | `tuple[Detection, ...]` | Zero or more detections |
| `model_name` | optional `str` | Model that generated the batch |
| `inference_ms` | optional `float` | One inference-call elapsed time |
| `timestamp_sec` | optional `float` | Source-frame timestamp |

`to_dict()` produces JSON-safe data. The next pipeline modules should consume
these dataclasses instead of importing Ultralytics result objects.

## Remaining Stage 1 boundaries

The command parser, target selector, coordinate transformer and result builder
remain intentionally unimplemented. In particular, no camera extrinsic values
are assumed in this vision-only issue.
