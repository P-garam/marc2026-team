"""Object/person/landmark detection on CCTV images (planned).

Intended responsibility: take a CCTV RGB image (as returned by
`marc_sdk.MARCClient.get_cctv_image`) and produce a batch of detections
(class, bounding box, confidence) for downstream target selection.

TODO: no detection model or logic implemented yet.
"""
