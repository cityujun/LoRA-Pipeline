from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from lora_pipeline.domain import PreparedDataset, TrainingJob, TrainingRequest
from lora_pipeline.services.training import ValidationSampleGenerator


class StubImageGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Path, str, int]] = []

    def generate(self, prompt: str, output_path: Path, *, base_model: str, resolution: int) -> Path:
        self.calls.append((prompt, output_path, base_model, resolution))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (resolution, resolution), color=(64, 128, 192))
        image.save(output_path)
        return output_path


def test_validation_sample_generator_creates_model_outputs(tmp_path: Path) -> None:
    validation_dir = tmp_path / "prepared" / "validation"
    validation_dir.mkdir(parents=True, exist_ok=True)
    source_image = validation_dir / "0000.png"
    Image.new("RGB", (512, 512), color=(255, 0, 0)).save(source_image)

    manifest_path = tmp_path / "prepared" / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "image_path": str(source_image),
                        "source_path": str(source_image),
                        "split": "validation",
                        "caption": "photo of <demo>, test model",
                    }
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    prepared_dataset = PreparedDataset(
        source_type="local",
        image_count=100,
        train_count=90,
        validation_count=10,
        manifest_path=manifest_path,
    )
    generator = ValidationSampleGenerator(image_generator=StubImageGenerator())
    job = TrainingJob(request=TrainingRequest(public_dataset="demo-dataset", resolution=256))

    manifest = generator.generate(prepared_dataset, tmp_path / "artifacts", job)

    assert manifest is not None
    generated_samples = json.loads(manifest.read_text(encoding="utf-8"))
    assert len(generated_samples) == 1
    assert Path(generated_samples[0]["image_path"]).exists()
    assert generated_samples[0]["augmentation"] is None
