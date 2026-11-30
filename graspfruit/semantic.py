"""Conservative RGB/mask consistency gate for the fixed fruit scene.

This gate uses the scene's red apples, yellow bananas and yellow-green pears.
Its scores are color fractions, not learned probabilities.  PASS supports a
coarse class only; it does not establish instance identity or mask accuracy.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .models import Observation, SegmentationResult

FRUIT_CLASSES = ("apple", "banana", "pear")
DEFAULT_CLIP_PROMPTS: dict[str, tuple[str, ...]] = {
    "apple": ("a photo of a red apple fruit", "a close-up of an apple on a table"),
    "banana": ("a photo of a yellow banana fruit", "a close-up of a banana on a table"),
    "pear": ("a photo of a green pear fruit", "a close-up of a pear on a table"),
    "background": ("an empty grey wooden tabletop", "a flat table surface with no fruit"),
}
# OpenCV uint8 hue units (0..179). Gaps deliberately leave ambiguous colors
# unclassified. Pure basket green (around H=60) is outside the pear band.
HUE_BANDS = {
    "apple": ((0, 10), (170, 179)),
    "banana": ((18, 30),),
    "pear": ((33, 55),),
}


@dataclass(frozen=True)
class SemanticConfig:
    min_mask_pixels: int = 100
    min_chromatic_pixels: int = 80
    min_saturation: int = 60
    min_value: int = 45
    # A majority of the supplied mask must carry visible color. More than
    # 45% achromatic/dark evidence remains UNKNOWN even with a pure hue peak.
    min_chromatic_fraction: float = 0.55
    min_class_fraction: float = 0.80
    min_margin: float = 0.25
    max_competing_fraction: float = 0.15
    min_main_component_fraction: float = 0.75
    banana_min_aspect: float = 1.8
    compact_max_aspect: float = 2.4

    def __post_init__(self) -> None:
        if self.min_mask_pixels < 1 or self.min_chromatic_pixels < 1:
            raise ValueError("semantic pixel thresholds must be positive")
        if not (0 <= self.min_saturation <= 255 and 0 <= self.min_value <= 255):
            raise ValueError("semantic saturation/value thresholds must be in 0..255")
        for name in (
            "min_chromatic_fraction", "min_class_fraction", "min_margin",
            "max_competing_fraction", "min_main_component_fraction",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in 0..1")
        if self.banana_min_aspect < 1 or self.compact_max_aspect < 1:
            raise ValueError("semantic aspect thresholds must be at least one")


@dataclass(frozen=True)
class SemanticCheck:
    status: str
    expected_class: str
    observed_class: str | None
    reason: str
    measurements: dict

    def to_dict(self) -> dict:
        return asdict(self)


class FruitSemanticGuard:
    def __init__(self, config: SemanticConfig | None = None) -> None:
        self.config = config if config is not None else SemanticConfig()

    def check(
        self,
        observation: Observation,
        segmentation: SegmentationResult,
        expected_class: str,
    ) -> SemanticCheck:
        if not isinstance(expected_class, str) or expected_class not in FRUIT_CLASSES:
            raise ValueError(f"unsupported expected fruit class: {expected_class!r}")
        rgb = observation.rgb
        mask = segmentation.mask
        if rgb.ndim != 3 or rgb.shape[2] != 3 or mask.ndim != 2 or mask.shape != rgb.shape[:2]:
            raise ValueError("semantic guard requires matching HxWx3 RGB and HxW mask")
        if rgb.dtype != np.uint8:
            raise ValueError("semantic guard requires uint8 RGB in 0..255")
        mask = mask.astype(bool, copy=False)
        config = self.config
        area = int(np.count_nonzero(mask))
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        chromatic = mask & (saturation >= config.min_saturation) & (value >= config.min_value)
        visible = int(np.count_nonzero(chromatic))
        visible_fraction = visible / area if area else 0.0
        scores = {}
        for kind, bands in HUE_BANDS.items():
            in_band = np.zeros(mask.shape, dtype=bool)
            for low, high in bands:
                in_band |= (hue >= low) & (hue <= high)
            scores[kind] = float(np.count_nonzero(chromatic & in_band) / visible) if visible else 0.0
        ranked = sorted(FRUIT_CLASSES, key=lambda kind: scores[kind], reverse=True)
        winner, runner_up = ranked[:2]
        margin = scores[winner] - scores[runner_up]
        measurements = {
            "mask_pixels": area,
            "chromatic_pixels": visible,
            "chromatic_fraction": float(visible_fraction),
            "nonchromatic_fraction": float(1 - visible_fraction) if area else 0.0,
            "low_saturation_fraction": float(np.count_nonzero(mask & (saturation < config.min_saturation)) / area) if area else 0.0,
            "dark_fraction": float(np.count_nonzero(mask & (value < config.min_value)) / area) if area else 0.0,
            "class_scores": scores,
            "winner_candidate": winner,
            "winner_margin": float(margin),
            "runner_up_score": scores[runner_up],
            "score_kind": "fraction of visible chromatic mask pixels; not a calibrated probability",
            "scope": "fixed red apple / yellow banana / yellow-green pear appearance; no instance identity check",
        }

        def unknown(reason: str) -> SemanticCheck:
            return SemanticCheck("UNKNOWN", expected_class, None, reason, measurements)

        if area < config.min_mask_pixels or visible < config.min_chromatic_pixels:
            return unknown("too few mask or visible color pixels for a class decision")
        if visible_fraction < config.min_chromatic_fraction:
            return unknown("too much achromatic, dark or background evidence in the mask")
        if scores[runner_up] >= config.max_competing_fraction:
            return unknown("multiple fruit color classes have substantial support")
        if scores[winner] < config.min_class_fraction or margin < config.min_margin:
            return unknown("no fruit color class has sufficient support and separation")

        # Geometry belongs to the largest visible-color component, so isolated
        # mask speckles cannot make a compact fruit appear long and thin.
        _, labels, stats, _ = cv2.connectedComponentsWithStats(chromatic.astype(np.uint8), 8)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        main_pixels = int(stats[largest, cv2.CC_STAT_AREA])
        main_fraction = main_pixels / visible
        points = cv2.findNonZero((labels == largest).astype(np.uint8))
        sides = cv2.minAreaRect(points)[1]
        aspect = float(max(sides) / max(min(sides), 1.0))
        measurements.update(main_component_fraction=float(main_fraction), main_component_aspect=aspect)
        if main_fraction < config.min_main_component_fraction:
            return unknown("visible color is fragmented across several components")
        if winner == "banana" and aspect < config.banana_min_aspect:
            return unknown("yellow evidence lacks an elongated banana-like silhouette")
        if winner in ("apple", "pear") and aspect > config.compact_max_aspect:
            return unknown("red or yellow-green evidence lacks a compact fruit-like silhouette")

        if winner == expected_class:
            return SemanticCheck("PASS", expected_class, winner,
                                 "independent visible color and coarse shape support the expected class",
                                 measurements)
        return SemanticCheck("CONFLICT", expected_class, winner,
                             "independent visible color and coarse shape support a different fruit class",
                             measurements)


@dataclass(frozen=True)
class ClipSemanticConfig:
    model_name: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    device: str = "auto"
    min_mask_pixels: int = 100
    crop_padding_ratio: float = 0.20
    min_probability: float = 0.50
    min_margin: float = 0.15
    max_background_probability: float = 0.35


class ClipSemanticGuard:
    """Open-vocabulary zero-shot semantic gate backed by OpenCLIP.

    Replaces fixed HSV hue intervals with image-text cosine similarity over the
    segmented object crop, remaining robust to lighting shifts and extensible to
    new object classes via prompt updates.
    """

    def __init__(
        self,
        config: ClipSemanticConfig | None = None,
        prompts: dict[str, tuple[str, ...]] | None = None,
        scorer: Callable[[np.ndarray, dict[str, tuple[str, ...]]], dict[str, float]] | None = None,
    ) -> None:
        self.config = config if config is not None else ClipSemanticConfig()
        self.prompts = prompts if prompts is not None else DEFAULT_CLIP_PROMPTS
        self._scorer = scorer
        self._model = None
        self._preprocess = None
        self._text_features: dict[str, object] = {}
        self._resolved_device: str = self.config.device

    def _pick_device(self, torch_module) -> str:
        requested = (self.config.device or "auto").strip().lower()
        if requested == "auto":
            return "cuda" if torch_module.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not torch_module.cuda.is_available():
            return "cpu"
        return requested

    def warmup(self) -> None:
        """Preload model weights and pre-encode text prompts before execution."""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None or self._scorer is not None:
            return
        try:
            import open_clip
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "CLIP semantic guard requires 'open-clip-torch'. "
                "Install it via: pip install open-clip-torch"
            ) from exc

        model, _, preprocess = open_clip.create_model_and_transforms(
            self.config.model_name, pretrained=self.config.pretrained
        )
        model.eval()
        resolved = self._pick_device(torch)
        try:
            device = torch.device(resolved)
            model.to(device)
        except RuntimeError:
            resolved = "cpu"
            device = torch.device("cpu")
            model.to(device)
        tokenizer = open_clip.get_tokenizer(self.config.model_name)

        text_features: dict[str, object] = {}
        with torch.inference_mode():
            for label, templates in self.prompts.items():
                tokens = tokenizer(list(templates)).to(device)
                feats = model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
                mean_feat = feats.mean(dim=0, keepdim=True)
                mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True)
                text_features[label] = mean_feat

        self._model = model
        self._preprocess = preprocess
        self._text_features = text_features
        self._resolved_device = resolved

    def _score_crop(self, crop_rgb: np.ndarray) -> dict[str, float]:
        if self._scorer is not None:
            return self._scorer(crop_rgb, self.prompts)
        self._ensure_loaded()
        import torch
        from PIL import Image

        device = torch.device(self._resolved_device)
        image = Image.fromarray(crop_rgb)
        tensor = self._preprocess(image).unsqueeze(0).to(device)
        labels = list(self._text_features.keys())
        text_matrix = torch.cat([self._text_features[k] for k in labels], dim=0)
        with torch.inference_mode():
            img_feat = self._model.encode_image(tensor)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            logit_scale = self._model.logit_scale.exp().clamp(max=100.0)
            logits = (logit_scale * img_feat @ text_matrix.T).squeeze(0)
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        return {label: float(prob) for label, prob in zip(labels, probs, strict=True)}

    def _extract_crop(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(mask)
        h, w = rgb.shape[:2]
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        pad_x = max(4, round((x2 - x1) * self.config.crop_padding_ratio))
        pad_y = max(4, round((y2 - y1) * self.config.crop_padding_ratio))
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = rgb[cy1:cy2, cx1:cx2].copy()
        local_mask = mask[cy1:cy2, cx1:cx2].astype(np.uint8)
        # Keep a 2-px boundary halo around the mask untouched for edge context,
        # and softly mute pixels outside the halo toward neutral gray so an
        # adjacent fruit of a different class cannot hijack CLIP scoring.
        kernel = np.ones((5, 5), dtype=np.uint8)
        keep = cv2.dilate(local_mask, kernel, iterations=1).astype(bool)
        if not keep.all():
            muted = (0.25 * crop.astype(np.float32) + 0.75 * 128.0).astype(np.uint8)
            crop[~keep] = muted[~keep]
        return crop

    def check(
        self,
        observation: Observation,
        segmentation: SegmentationResult,
        expected_class: str,
    ) -> SemanticCheck:
        if not isinstance(expected_class, str) or expected_class not in FRUIT_CLASSES:
            raise ValueError(f"unsupported expected fruit class: {expected_class!r}")
        rgb = observation.rgb
        mask = segmentation.mask.astype(bool, copy=False)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or mask.ndim != 2 or mask.shape != rgb.shape[:2]:
            raise ValueError("semantic guard requires matching HxWx3 RGB and HxW mask")
        area = int(np.count_nonzero(mask))
        if area < self.config.min_mask_pixels:
            return SemanticCheck(
                "UNKNOWN",
                expected_class,
                None,
                "too few mask pixels for CLIP semantic verification",
                {"backend": "clip", "mask_pixels": area},
            )

        started = time.perf_counter()
        crop = self._extract_crop(rgb, mask)
        raw_probs = self._score_crop(crop)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        fruit_probs = {cls: float(raw_probs.get(cls, 0.0)) for cls in FRUIT_CLASSES}
        bg_prob = float(raw_probs.get("background", 0.0))
        ranked = sorted(FRUIT_CLASSES, key=lambda cls: fruit_probs[cls], reverse=True)
        winner, runner_up = ranked[0], ranked[1]
        winner_prob = fruit_probs[winner]
        margin = winner_prob - fruit_probs[runner_up]
        measurements = {
            "backend": "clip",
            "model_name": self.config.model_name,
            "pretrained": self.config.pretrained,
            "device": self._resolved_device,
            "mask_pixels": area,
            "crop_shape": list(crop.shape[:2]),
            "class_probabilities": fruit_probs,
            "background_probability": bg_prob,
            "winner_candidate": winner,
            "winner_probability": winner_prob,
            "winner_margin": margin,
            "inference_ms": round(elapsed_ms, 2),
            "scope": "open_vocabulary_clip_crop_verification",
        }

        if bg_prob > self.config.max_background_probability or bg_prob >= winner_prob:
            return SemanticCheck(
                "UNKNOWN",
                expected_class,
                None,
                "CLIP indicates the segmented region is background or ambiguous",
                measurements,
            )
        if winner_prob < self.config.min_probability or margin < self.config.min_margin:
            return SemanticCheck(
                "UNKNOWN",
                expected_class,
                None,
                "CLIP probability or class separation is below threshold",
                measurements,
            )
        if winner == expected_class:
            return SemanticCheck(
                "PASS",
                expected_class,
                winner,
                "CLIP zero-shot verification supports the expected class",
                measurements,
            )
        return SemanticCheck(
            "CONFLICT",
            expected_class,
            winner,
            "CLIP zero-shot verification supports a different fruit class",
            measurements,
        )


def build_semantic_guard(
    backend: str = "hsv",
    *,
    clip_config: ClipSemanticConfig | None = None,
) -> FruitSemanticGuard | ClipSemanticGuard:
    normalized = backend.strip().lower()
    if normalized == "hsv":
        return FruitSemanticGuard()
    if normalized == "clip":
        return ClipSemanticGuard(config=clip_config)
    raise ValueError(f"unsupported semantic guard backend: {backend!r}")
