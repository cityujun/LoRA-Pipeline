from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageOps

from lora_pipeline.domain import PreparedDataset, TrainingRequest

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_IMAGE_SIDE = 256
MAX_ASPECT_RATIO = 2.5
MAX_AUGMENTED_SAMPLES = 128


class DatasetValidationError(ValueError):
    pass


class DatasetService:
    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir

    def prepare(self, job_id: str, request: TrainingRequest) -> PreparedDataset:
        output_dir = self.work_dir / "runs" / job_id / "data"
        output_dir.mkdir(parents=True, exist_ok=True)

        if request.dataset_path:
            return self._prepare_local_dataset(output_dir, request)
        return self._prepare_public_dataset(output_dir, request)

    def _prepare_local_dataset(self, output_dir: Path, request: TrainingRequest) -> PreparedDataset:
        dataset_path = request.dataset_path
        if dataset_path is None:
            raise DatasetValidationError("Dataset path is required for local dataset preparation.")
        if not dataset_path.exists() or not dataset_path.is_dir():
            raise DatasetValidationError(f"Dataset path does not exist: {dataset_path}")

        image_paths = sorted(
            path for path in dataset_path.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
        )
        raw_image_count = len(image_paths)
        if raw_image_count < 100 or raw_image_count > 1000:
            raise DatasetValidationError("Dataset must contain between 100 and 1000 images.")

        accepted_images: list[dict[str, object]] = []
        rejected_images: list[dict[str, str]] = []
        widths: list[int] = []
        heights: list[int] = []
        for path in image_paths:
            try:
                with Image.open(path) as image:
                    image.load()
                    issues = self._quality_issues(image)
                    if issues:
                        rejected_images.append({"path": str(path), "reason": "; ".join(issues)})
                        continue
                    widths.append(image.width)
                    heights.append(image.height)
                    accepted_images.append(
                        {
                            "source_path": path,
                            "stem": path.stem,
                            "width": image.width,
                            "height": image.height,
                            "caption": self._generate_caption(request, path.stem),
                        }
                    )
            except OSError as exc:
                rejected_images.append({"path": str(path), "reason": f"failed to read image: {exc}"})

        image_count = len(accepted_images)
        if image_count < 20:
            raise DatasetValidationError("Not enough valid images after quality filtering.")

        validation_count = max(10, int(image_count * 0.1))
        if validation_count >= image_count:
            raise DatasetValidationError("Not enough images left for train/validation split.")
        train_count = image_count - validation_count
        validation_records = accepted_images[:validation_count]
        train_records = accepted_images[validation_count:]

        processed_root = output_dir / "processed"
        train_dir = processed_root / "train"
        validation_dir = processed_root / "validation"
        train_dir.mkdir(parents=True, exist_ok=True)
        validation_dir.mkdir(parents=True, exist_ok=True)

        manifest_entries: list[dict[str, object]] = []
        augmented_count = 0
        manifest_entries.extend(
            self._materialize_split(train_records, train_dir, "train", request, enable_augmentation=True)
        )
        augmented_count += sum(1 for entry in manifest_entries if entry["is_augmented"])
        validation_entries = self._materialize_split(
            validation_records,
            validation_dir,
            "validation",
            request,
            enable_augmentation=False,
        )
        manifest_entries.extend(validation_entries)

        manifest = {
            "source": "local",
            "dataset_root": str(dataset_path),
            "resolution": request.resolution,
            "entries": manifest_entries,
            "rejected": rejected_images,
            "stats": {
                "avg_width": round(mean(widths), 2),
                "avg_height": round(mean(heights), 2),
                "raw_image_count": raw_image_count,
                "image_count": image_count,
                "filtered_image_count": len(rejected_images),
                "augmented_image_count": augmented_count,
                "train_count": train_count,
                "validation_count": validation_count,
            },
        }
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return PreparedDataset(
            source_type="local",
            image_count=image_count,
            train_count=train_count,
            validation_count=validation_count,
            manifest_path=manifest_path,
            sample_prompts=[
                str(record["caption"]) for record in train_records[: min(3, len(train_records))]
            ],
            raw_image_count=raw_image_count,
            filtered_image_count=len(rejected_images),
            augmented_image_count=augmented_count,
        )

    def _prepare_public_dataset(self, output_dir: Path, request: TrainingRequest) -> PreparedDataset:
        dataset_name = request.public_dataset or "demo-dataset"
        image_count = 200
        validation_count = 20
        train_count = 180
        augmented_count = min(train_count, 64)
        entries: list[dict[str, object]] = []
        for index in range(image_count):
            split = "validation" if index < validation_count else "train"
            stem = f"sample_{index:04d}"
            entries.append(
                {
                    "image_path": f"{dataset_name}/{stem}.png",
                    "source_path": f"{dataset_name}/{stem}.png",
                    "split": split,
                    "caption": self._generate_caption(request, stem),
                    "is_augmented": False,
                    "augmentation": None,
                }
            )
        for index in range(augmented_count):
            stem = f"sample_{validation_count + index:04d}"
            entries.append(
                {
                    "image_path": f"{dataset_name}/{stem}_flip.png",
                    "source_path": f"{dataset_name}/{stem}.png",
                    "split": "train",
                    "caption": self._generate_caption(request, stem, augmentation="mirrored"),
                    "is_augmented": True,
                    "augmentation": "horizontal_flip",
                }
            )
        manifest = {
            "source": "public",
            "dataset": dataset_name,
            "resolution": request.resolution,
            "entries": entries,
            "stats": {
                "raw_image_count": image_count,
                "image_count": image_count,
                "filtered_image_count": 0,
                "augmented_image_count": augmented_count,
                "train_count": train_count,
                "validation_count": validation_count,
                "note": "Replace with Hugging Face datasets or object storage ingestion in production.",
            },
        }
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return PreparedDataset(
            source_type="public",
            image_count=image_count,
            train_count=train_count,
            validation_count=validation_count,
            manifest_path=manifest_path,
            sample_prompts=[self._generate_caption(request, f"sample_{index:04d}") for index in range(3)],
            raw_image_count=image_count,
            filtered_image_count=0,
            augmented_image_count=augmented_count,
        )

    def _quality_issues(self, image: Image.Image) -> list[str]:
        issues: list[str] = []
        width, height = image.size
        if width <= 0 or height <= 0:
            issues.append("invalid image dimensions")
            return issues
        if min(width, height) < MIN_IMAGE_SIDE:
            issues.append(f"minimum side {min(width, height)} < {MIN_IMAGE_SIDE}")
        aspect_ratio = max(width / height, height / width)
        if aspect_ratio > MAX_ASPECT_RATIO:
            issues.append(f"aspect ratio {aspect_ratio:.2f} > {MAX_ASPECT_RATIO:.2f}")
        return issues

    def _generate_caption(
        self,
        request: TrainingRequest,
        stem: str,
        augmentation: str | None = None,
    ) -> str:
        normalized_stem = stem.replace("_", " ").replace("-", " ").strip()
        parts = [
            f"photo of {request.trigger_word}",
            request.model_name.replace("-", " "),
        ]
        if normalized_stem:
            parts.append(normalized_stem)
        if augmentation:
            parts.append(augmentation)
        return ", ".join(parts)

    def _preprocess_image(self, image: Image.Image, resolution: int) -> Image.Image:
        processed = ImageOps.exif_transpose(image).convert("RGB")
        return ImageOps.fit(processed, (resolution, resolution), method=Image.Resampling.LANCZOS)

    def _materialize_split(
        self,
        records: list[dict[str, object]],
        split_dir: Path,
        split: str,
        request: TrainingRequest,
        enable_augmentation: bool,
    ) -> list[dict[str, object]]:
        entries: list[dict[str, object]] = []
        augmentation_budget = min(len(records), MAX_AUGMENTED_SAMPLES) if enable_augmentation else 0

        for index, record in enumerate(records):
            source_path = Path(str(record["source_path"]))
            with Image.open(source_path) as image:
                processed = self._preprocess_image(image, request.resolution)
                output_path = split_dir / f"{index:04d}.png"
                processed.save(output_path)

                entries.append(
                    {
                        "image_path": str(output_path),
                        "source_path": str(source_path),
                        "split": split,
                        "caption": str(record["caption"]),
                        "width": request.resolution,
                        "height": request.resolution,
                        "is_augmented": False,
                        "augmentation": None,
                    }
                )

                if index < augmentation_budget:
                    augmented = ImageOps.mirror(processed)
                    augmented_path = split_dir / f"{index:04d}_flip.png"
                    augmented.save(augmented_path)
                    entries.append(
                        {
                            "image_path": str(augmented_path),
                            "source_path": str(source_path),
                            "split": split,
                            "caption": self._generate_caption(
                                request,
                                str(record["stem"]),
                                augmentation="mirrored",
                            ),
                            "width": request.resolution,
                            "height": request.resolution,
                            "is_augmented": True,
                            "augmentation": "horizontal_flip",
                        }
                    )

        return entries
