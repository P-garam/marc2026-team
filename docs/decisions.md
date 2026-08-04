# Team Decision Log

## 2026-08-04 - Stage 1 common interface v0.1

- Manage cross-module `ParsedCommand`, `Detection`, `DetectionBatch`, and
  `SelectedTarget` contracts in `agent/schemas.py`.
- Convert Vision-local `source_id` to common `camera_id` before handing the
  detector result to another module.
- Keep Vision-only `model_name`, `inference_ms`, `timestamp_sec`, `prompt`, and
  `mask_rle` fields local until their common meaning is agreed.
- Keep `near_landmark` and `situation` optional in the first Vision output.

## 2026-08-04 — First stored-image detector

- Use **YOLOE-26N-Seg** for the first Stage 1 detector implementation.
- Reason: on COCO128 it had the highest precision (69.20%), the highest micro
  F1 (65.64%, effectively tied with Grounding DINO-Tiny at 65.18%), and the
  lowest median latency (14.47 ms, 69.10 FPS) among the three candidates.
- Use Grounding DINO-Tiny as the fallback candidate when a low-confidence or
  missed frame needs a second pass; it had higher recall and macro F1.
- Do not choose OWLv2 as the primary detector at the tested threshold because
  its high recall came with 524 false positives and 33.67% precision.
- Keep the detector output independent of Ultralytics by converting it to
  `Detection`/`DetectionBatch` immediately.
- Initially keep those contracts local to `agent.vision_detector.types`; this
  temporary boundary is superseded by the common interface v0.1 decision above.
- Keep all weights out of Git. Runtime must use locally prepared assets.
- Before competition use, verify the Ultralytics/YOLOE AGPL-3.0 licensing fit
  and rerun the comparison on representative MARC CCTV frames.
