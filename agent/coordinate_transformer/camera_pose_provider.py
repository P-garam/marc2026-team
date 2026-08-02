"""Camera pose (extrinsics) provider (planned).

Intended responsibility: supply each CCTV camera's world pose/extrinsics to
`transformer.py`. The official SDK (`marc_sdk`) currently exposes camera
*intrinsics* only via `get_cctv_info()`; how extrinsics are obtained
(e.g. TF, a config file, or another mechanism) is not yet confirmed and
needs verification against the running platform (Ubuntu + RTX).

TODO: no implementation yet. Do not hardcode camera extrinsics here until
this is verified against the actual platform.
"""
