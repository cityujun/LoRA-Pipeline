from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Protocol

from PIL import Image

from lora_pipeline.domain import GeneratedSample


class ClipScoreEvaluatorProtocol(Protocol):
    def score(self, samples: list[GeneratedSample]) -> float:
        ...


class ClipScoreBackendUnavailableError(RuntimeError):
    pass


class ClipScoreEvaluator:
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        batch_size: int = 8,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._device = device
        self._model = None
        self._processor = None
        self._torch = None

    def score(self, samples: list[GeneratedSample]) -> float:
        if not samples:
            raise ValueError("At least one generated sample is required to compute CLIP score.")
        self._ensure_backend()
        assert self._torch is not None
        assert self._model is not None
        assert self._processor is not None

        similarities: list[float] = []
        with self._torch.no_grad():
            for start in range(0, len(samples), self.batch_size):
                batch = samples[start : start + self.batch_size]
                texts = [sample.prompt for sample in batch]
                images = [self._load_image(sample.image_path) for sample in batch]
                inputs = self._processor(
                    text=texts,
                    images=images,
                    return_tensors="pt",
                    padding=True,
                )
                inputs = {key: value.to(self._device) for key, value in inputs.items()}
                image_features = self._model.get_image_features(pixel_values=inputs["pixel_values"])
                text_features = self._model.get_text_features(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                batch_scores = (image_features * text_features).sum(dim=-1)
                similarities.extend(float(score) for score in batch_scores.cpu().tolist())
        return sum(similarities) / len(similarities)

    def _ensure_backend(self) -> None:
        if self._model is not None and self._processor is not None and self._torch is not None:
            return
        try:
            torch = import_module("torch")
            transformers = import_module("transformers")
        except ImportError as exc:
            raise ClipScoreBackendUnavailableError(
                "CLIP scoring requires torch and transformers. Install them to enable real evaluation."
            ) from exc

        self._torch = torch
        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = transformers.CLIPProcessor.from_pretrained(self.model_name)
        self._model = transformers.CLIPModel.from_pretrained(self.model_name).to(self._device)
        self._model.eval()

    def _load_image(self, image_path: Path) -> Image.Image:
        with Image.open(image_path) as image:
            return image.convert("RGB")
