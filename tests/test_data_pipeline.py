from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from lora_pipeline.domain import TrainingRequest
from lora_pipeline.services.data import DatasetService, DatasetValidationError


@pytest.fixture()
def image_dataset(tmp_path: Path) -> Path:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    for index in range(120):
        image = Image.new("RGB", (512, 512), color=(index % 255, 128, 128))
        image.save(dataset_dir / f"image_{index:03d}.png")
    return dataset_dir


def test_prepare_local_dataset(image_dataset: Path, tmp_path: Path) -> None:
    service = DatasetService(tmp_path)
    request = TrainingRequest(dataset_path=image_dataset)

    prepared = service.prepare("job-1", request)
    manifest = json.loads(prepared.manifest_path.read_text(encoding="utf-8"))

    assert prepared.image_count == 120
    assert prepared.raw_image_count == 120
    assert prepared.filtered_image_count == 0
    assert prepared.train_count == 108
    assert prepared.validation_count == 12
    assert prepared.augmented_image_count == 108
    assert prepared.manifest_path.exists()
    assert len(prepared.sample_prompts) == 3
    assert "<demo>" in prepared.sample_prompts[0]
    assert manifest["stats"]["augmented_image_count"] == 108
    assert len(manifest["entries"]) == 120 + 108
    assert all(entry["caption"] for entry in manifest["entries"])
    assert any(entry["is_augmented"] for entry in manifest["entries"])
    assert Path(manifest["entries"][0]["image_path"]).exists()


def test_reject_small_dataset(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "small"
    dataset_dir.mkdir()
    for index in range(50):
        image = Image.new("RGB", (256, 256), color=(255, 0, 0))
        image.save(dataset_dir / f"image_{index:03d}.png")

    service = DatasetService(tmp_path)
    request = TrainingRequest(dataset_path=dataset_dir)

    with pytest.raises(DatasetValidationError):
        service.prepare("job-2", request)


def test_quality_filter_excludes_invalid_images(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "mixed"
    dataset_dir.mkdir()
    for index in range(100):
        image = Image.new("RGB", (512, 512), color=(index % 255, 64, 128))
        image.save(dataset_dir / f"good_{index:03d}.png")
    for index in range(20):
        image = Image.new("RGB", (128, 512), color=(255, 255, 0))
        image.save(dataset_dir / f"bad_{index:03d}.png")

    service = DatasetService(tmp_path)
    request = TrainingRequest(dataset_path=dataset_dir)

    prepared = service.prepare("job-3", request)
    manifest = json.loads(prepared.manifest_path.read_text(encoding="utf-8"))

    assert prepared.raw_image_count == 120
    assert prepared.image_count == 100
    assert prepared.filtered_image_count == 20
    assert len(manifest["rejected"]) == 20
    assert "minimum side" in manifest["rejected"][0]["reason"]


def test_prepare_public_dataset_generates_captions_and_augmentation(tmp_path: Path) -> None:
    service = DatasetService(tmp_path)
    request = TrainingRequest(public_dataset="pokemon-blip-demo", model_name="pokemon-style-lora")

    prepared = service.prepare("job-4", request)
    manifest = json.loads(prepared.manifest_path.read_text(encoding="utf-8"))

    assert prepared.source_type == "public"
    assert prepared.image_count == 200
    assert prepared.validation_count == 20
    assert prepared.augmented_image_count == 64
    assert manifest["entries"][0]["caption"].startswith("photo of <demo>")
    assert any(entry["is_augmented"] for entry in manifest["entries"])
