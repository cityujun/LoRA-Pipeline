from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Protocol


class ValidationImageGenerator(Protocol):
    def generate(self, prompt: str, output_path: Path, *, base_model: str, resolution: int) -> Path:
        ...


class GenerationBackendUnavailableError(RuntimeError):
    pass


class DiffusersImageGenerator:
    def __init__(
        self,
        torch_dtype: str = "float16",
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        device: str | None = None,
    ) -> None:
        self.torch_dtype = torch_dtype
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.device = device
        self._pipeline_cache: dict[str, object] = {}
        self._torch = None
        self._diffusers = None

    def generate(self, prompt: str, output_path: Path, *, base_model: str, resolution: int) -> Path:
        self._ensure_backend()
        assert self._torch is not None
        pipeline = self._get_pipeline(base_model)
        generator_kwargs = {
            "prompt": prompt,
            "height": resolution,
            "width": resolution,
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
        }
        image = pipeline(**generator_kwargs).images[0]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)
        return output_path

    def _ensure_backend(self) -> None:
        if self._torch is not None and self._diffusers is not None:
            return
        try:
            self._torch = import_module("torch")
            self._diffusers = import_module("diffusers")
        except ImportError as exc:
            raise GenerationBackendUnavailableError(
                "Real validation image generation requires torch and diffusers. Install the generation extras to enable it."
            ) from exc
        if self.device is None:
            self.device = "cuda" if self._torch.cuda.is_available() else "cpu"

    def _get_pipeline(self, base_model: str):
        if base_model in self._pipeline_cache:
            return self._pipeline_cache[base_model]
        assert self._torch is not None
        assert self._diffusers is not None
        dtype = getattr(self._torch, self.torch_dtype, self._torch.float32)
        pipeline = self._diffusers.AutoPipelineForText2Image.from_pretrained(
            base_model,
            torch_dtype=dtype,
        )
        pipeline = pipeline.to(self.device)
        pipeline.set_progress_bar_config(disable=True)
        self._pipeline_cache[base_model] = pipeline
        return pipeline

