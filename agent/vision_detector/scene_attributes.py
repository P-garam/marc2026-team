"""Generic image-level scene attribute producer (MobileCLIP / OpenCLIP).

Ports the validated offline encoder from
``tools/vision_training/benchmark_scene_attributes.OpenClipSceneEncoder``
(efeb27) into the Stage 1 Vision package.

Primary ``DetectionBatch.scene_attributes`` values are **raw cosine
similarities** (normalized image/text embeddings). Cross-camera softmax
scores are diagnostic only — they are not calibrated probabilities and
depend on the current camera set.
"""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

from agent.schemas import DetectionBatch
from agent.vision_detector.image_adapter import RGBFrame

logger = logging.getLogger(__name__)

# Validated Apple MobileCLIP2-S0 checkpoint (do not confuse with YOLOE mobileclip2_b.ts).
MOBILECLIP2_S0_SHA256 = (
    "bc3bc861baa680df2f9e3dc1aa0acbe5a21af21032df385026dda70c33505aa6"
)
DEFAULT_SCENE_MODEL_NAME = "MobileCLIP2-S0"
DEFAULT_SCENE_MODEL_PATH = "models/mobileclip2_s0.pt"
DEFAULT_SCENE_IMAGE_SIZE = 224
DEFAULT_SCENE_TEMPLATE = "a CCTV image of {region_hint}"
_SCENE_FLAG_ENV = "MARC_SCENE_ATTRIBUTES_R01"
_SCENE_MODEL_PATH_ENV = "MARC_SCENE_MODEL_PATH"
_SCENE_MODEL_NAME_ENV = "MARC_SCENE_MODEL_NAME"


def scene_attributes_enabled(raw: Optional[str] = None) -> bool:
    """Return True only when ``MARC_SCENE_ATTRIBUTES_R01`` is truthy (default off)."""
    if raw is None:
        raw = os.environ.get(_SCENE_FLAG_ENV)
    if raw is None:
        return False
    text = str(raw).strip().lower()
    return text in {"1", "true", "yes", "on"}


def usable_region_hint(region_hint: Optional[str]) -> Optional[str]:
    """Return stripped hint, or None when inference must be skipped."""
    if region_hint is None:
        return None
    text = str(region_hint).strip()
    if not text:
        return None
    if text.lower() in {"unknown", "none", "null"}:
        return None
    return text


def render_prompts(region_hint: str, templates: Sequence[str]) -> tuple[str, ...]:
    """Render prompt templates with an arbitrary region_hint (benchmark port)."""
    hint = str(region_hint).strip()
    if not hint:
        raise ValueError("region_hint must not be empty")
    if not templates:
        raise ValueError("at least one prompt template is required")
    prompts = []
    for template in templates:
        value = str(template)
        if "{region_hint}" not in value:
            raise ValueError("prompt template must contain {region_hint}")
        rendered = value.format(region_hint=hint).strip()
        if not rendered:
            raise ValueError("rendered prompt must not be empty")
        prompts.append(rendered)
    return tuple(prompts)


def softmax_scores(
    scores: Mapping[str, float], logit_scale: float
) -> dict[str, float]:
    """Cross-camera softmax for diagnostics only (not a calibrated probability)."""
    if not scores:
        raise ValueError("scores must not be empty")
    scale = float(logit_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("logit_scale must be finite and positive")
    values = {key: float(value) for key, value in scores.items()}
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("raw similarities must be finite")
    maximum = max(value * scale for value in values.values())
    exponentials = {
        key: math.exp(value * scale - maximum) for key, value in values.items()
    }
    denominator = sum(exponentials.values())
    return {key: value / denominator for key, value in exponentials.items()}


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_torch_device(value: str) -> str:
    device = str(value).strip().lower()
    if not device:
        raise ValueError("device must not be empty")
    if device.isdigit():
        return f"cuda:{device}"
    return device


@dataclass(frozen=True)
class SceneCameraScore:
    """One camera's scene evidence for a single region_hint."""

    camera_id: str
    raw_similarity: float
    normalized_score: float  # diagnostic; not probability
    rank: int
    latency_ms: float


@dataclass(frozen=True)
class SceneAttributeResult:
    """Producer output for one lightweight frame generation."""

    region_hint: str
    prompts: tuple[str, ...]
    scores: tuple[SceneCameraScore, ...]
    text_latency_ms: float
    total_latency_ms: float
    logit_scale: float

    def attributes_by_camera(self) -> dict[str, dict[str, float]]:
        """Primary contract: raw cosine similarity under the canonical hint key."""
        return {
            row.camera_id: {self.region_hint: float(row.raw_similarity)}
            for row in self.scores
        }


class SceneEncoder(Protocol):
    """Minimal encoder surface used by ``SceneAttributeProducer`` (testable)."""

    def encode_text(self, prompts: Sequence[str]) -> Any: ...

    def encode_image_frame(self, frame: RGBFrame) -> Any: ...

    def similarity(self, image_features: Any, text_features: Any) -> float: ...

    def logit_scale(self) -> float: ...


class OpenClipSceneEncoder:
    """Explicit-checkpoint OpenCLIP adapter (ported from efeb27 benchmark).

    No automatic weight download. Expects a full multimodal checkpoint such as
    Apple MobileCLIP2-S0 (``mobileclip2_s0.pt``), not YOLOE's ``mobileclip2_b.ts``.
    """

    def __init__(
        self,
        *,
        model_name: str,
        weights: Path,
        device: str,
        image_size: int = DEFAULT_SCENE_IMAGE_SIZE,
        zero_image_normalization: bool = True,
        reparameterize: bool = False,
        expected_sha256: Optional[str] = MOBILECLIP2_S0_SHA256,
    ) -> None:
        import open_clip
        import torch

        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(weights)
        if expected_sha256:
            digest = sha256_file(weights)
            if digest != expected_sha256:
                raise ValueError(
                    f"scene weight SHA256 mismatch for {weights}: "
                    f"got {digest}, expected {expected_sha256}"
                )

        kwargs: dict[str, Any] = {}
        if zero_image_normalization:
            kwargs.update(image_mean=(0.0, 0.0, 0.0), image_std=(1.0, 1.0, 1.0))
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=str(weights.resolve()),
            force_image_size=image_size,
            **kwargs,
        )
        if reparameterize:
            try:
                from mobileclip.modules.common.mobileone import reparameterize_model
            except ImportError as error:
                raise RuntimeError(
                    "MobileCLIP reparameterization requested but mobileclip "
                    "is not installed"
                ) from error
            model = reparameterize_model(model)

        self.torch = torch
        self.model = model.eval().to(device)
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model_name = model_name
        self.weights = weights.resolve()
        self.device = device
        self.image_size = image_size
        self.zero_image_normalization = zero_image_normalization
        self.reparameterized = reparameterize

    def encode_text(self, prompts: Sequence[str]):
        torch = self.torch
        tokens = self.tokenizer(list(prompts)).to(self.device)
        with torch.inference_mode():
            features = self.model.encode_text(tokens, normalize=True).float()
            features = features.mean(dim=0, keepdim=True)
            features = features / features.norm(dim=-1, keepdim=True)
        return features

    def encode_image_frame(self, frame: RGBFrame):
        """Encode one in-memory RGBFrame (same preprocess as path-based benchmark)."""
        from PIL import Image

        torch = self.torch
        array = frame.to_ndarray()
        image = self.preprocess(Image.fromarray(array)).unsqueeze(0)
        image = image.to(self.device)
        with torch.inference_mode():
            return self.model.encode_image(image, normalize=True).float()

    def encode_image_path(self, path: Path):
        """Path encode — kept for offline parity with the benchmark helper."""
        from PIL import Image

        torch = self.torch
        image = self.preprocess(Image.open(path).convert("RGB")).unsqueeze(0)
        image = image.to(self.device)
        with torch.inference_mode():
            return self.model.encode_image(image, normalize=True).float()

    @staticmethod
    def similarity(image_features: Any, text_features: Any) -> float:
        return float((image_features @ text_features.T).item())

    def logit_scale(self) -> float:
        value = getattr(self.model, "logit_scale", None)
        if value is None:
            return 1.0
        return float(value.detach().float().exp().clamp(max=100.0).item())


class SceneAttributeProducer:
    """Score CCTV frames against an arbitrary Parser region_hint.

    Text embeddings are computed once per call; image embeddings once per camera.
    """

    def __init__(
        self,
        encoder: Optional[SceneEncoder] = None,
        *,
        templates: Sequence[str] = (DEFAULT_SCENE_TEMPLATE,),
    ) -> None:
        self._encoder = encoder
        self._templates = tuple(templates) if templates else (DEFAULT_SCENE_TEMPLATE,)
        self._text_encode_calls = 0
        self._image_encode_calls = 0

    @property
    def text_encode_calls(self) -> int:
        return self._text_encode_calls

    @property
    def image_encode_calls(self) -> int:
        return self._image_encode_calls

    def reset_call_counts(self) -> None:
        self._text_encode_calls = 0
        self._image_encode_calls = 0

    def ensure_encoder(self) -> SceneEncoder:
        if self._encoder is not None:
            return self._encoder
        model_name = os.environ.get(_SCENE_MODEL_NAME_ENV, DEFAULT_SCENE_MODEL_NAME)
        model_path = Path(
            os.environ.get(_SCENE_MODEL_PATH_ENV, DEFAULT_SCENE_MODEL_PATH)
        )
        device_raw = os.environ.get("MARC_SCENE_DEVICE", "0")
        try:
            import torch

            if device_raw == "0" and not torch.cuda.is_available():
                device = "cpu"
            else:
                device = resolve_torch_device(device_raw)
        except Exception:
            device = resolve_torch_device(device_raw)
        self._encoder = OpenClipSceneEncoder(
            model_name=str(model_name),
            weights=model_path,
            device=device,
            image_size=DEFAULT_SCENE_IMAGE_SIZE,
            zero_image_normalization=True,
            reparameterize=False,
            expected_sha256=MOBILECLIP2_S0_SHA256,
        )
        return self._encoder

    def score_frames(
        self,
        frames: Sequence[RGBFrame],
        region_hint: str,
    ) -> SceneAttributeResult:
        hint = usable_region_hint(region_hint)
        if hint is None:
            raise ValueError("region_hint is not usable")
        if not frames:
            raise ValueError("frames must not be empty")

        encoder = self.ensure_encoder()
        prompts = render_prompts(hint, self._templates)
        t0 = time.perf_counter()
        text_features = encoder.encode_text(prompts)
        self._text_encode_calls += 1
        text_latency_ms = (time.perf_counter() - t0) * 1000.0

        raw: dict[str, float] = {}
        per_cam_ms: dict[str, float] = {}
        for frame in frames:
            started = time.perf_counter()
            image_features = encoder.encode_image_frame(frame)
            self._image_encode_calls += 1
            elapsed = (time.perf_counter() - started) * 1000.0
            raw[frame.camera_id] = float(
                encoder.similarity(image_features, text_features)
            )
            per_cam_ms[frame.camera_id] = elapsed

        scale = float(encoder.logit_scale())
        normalized = softmax_scores(raw, scale)
        ordering = sorted(raw, key=lambda camera: (-float(raw[camera]), camera))
        scores = tuple(
            SceneCameraScore(
                camera_id=camera,
                raw_similarity=float(raw[camera]),
                normalized_score=float(normalized[camera]),
                rank=index + 1,
                latency_ms=float(per_cam_ms[camera]),
            )
            for index, camera in enumerate(ordering)
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return SceneAttributeResult(
            region_hint=hint,
            prompts=prompts,
            scores=scores,
            text_latency_ms=text_latency_ms,
            total_latency_ms=total_ms,
            logit_scale=scale,
        )


def merge_scene_attributes(
    batches: Sequence[DetectionBatch],
    attributes_by_camera: Mapping[str, Mapping[str, float]],
) -> list[DetectionBatch]:
    """Replace each batch's ``scene_attributes`` for matching camera_id.

    Detections and geometry metadata are preserved. Cameras without a score
    keep an empty ``scene_attributes`` dict (overwrite policy: clear stale).
    """
    merged: list[DetectionBatch] = []
    for batch in batches:
        attrs = dict(attributes_by_camera.get(batch.camera_id, {}))
        merged.append(
            DetectionBatch(
                camera_id=batch.camera_id,
                image_width=batch.image_width,
                image_height=batch.image_height,
                detections=batch.detections,
                scene_attributes=attrs,
            )
        )
    return merged


__all__ = [
    "DEFAULT_SCENE_IMAGE_SIZE",
    "DEFAULT_SCENE_MODEL_NAME",
    "DEFAULT_SCENE_MODEL_PATH",
    "DEFAULT_SCENE_TEMPLATE",
    "MOBILECLIP2_S0_SHA256",
    "OpenClipSceneEncoder",
    "SceneAttributeProducer",
    "SceneAttributeResult",
    "SceneCameraScore",
    "SceneEncoder",
    "merge_scene_attributes",
    "render_prompts",
    "resolve_torch_device",
    "scene_attributes_enabled",
    "sha256_file",
    "softmax_scores",
    "usable_region_hint",
]
