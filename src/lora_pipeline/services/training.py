from __future__ import annotations

import json
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from pathlib import Path

from lora_pipeline.domain import GeneratedSample, PreparedDataset, TrainingArtifact, TrainingJob, TrainingMetrics
from lora_pipeline.services.image_generation import DiffusersImageGenerator


class LoraTrainer(ABC):
    @abstractmethod
    def run(self, job: TrainingJob, prepared_dataset: PreparedDataset, gpu_ids: list[int], work_dir: Path) -> tuple[TrainingArtifact, TrainingMetrics]:
        raise NotImplementedError


class ValidationSampleGenerator:
    def __init__(self, image_generator: DiffusersImageGenerator | None = None) -> None:
        self.image_generator = image_generator or DiffusersImageGenerator()

    def generate(
        self,
        prepared_dataset: PreparedDataset,
        output_dir: Path,
        job: TrainingJob,
    ) -> Path | None:
        manifest_payload = json.loads(prepared_dataset.manifest_path.read_text(encoding="utf-8"))
        validation_entries = [
            entry for entry in manifest_payload.get("entries", []) if entry.get("split") == "validation"
        ]
        if not validation_entries:
            return None

        samples_dir = output_dir / "generated_samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        generated_samples: list[GeneratedSample] = []
        for index, entry in enumerate(validation_entries):
            sample_path = samples_dir / f"sample_{index:04d}.png"
            prompt = str(entry["caption"])
            self.image_generator.generate(
                prompt,
                sample_path,
                base_model=job.request.base_model,
                resolution=job.request.resolution,
            )
            generated_samples.append(
                GeneratedSample(
                    prompt=prompt,
                    image_path=sample_path,
                    split="validation",
                    source_path=Path(str(entry["source_path"])),
                    is_augmented=False,
                    augmentation=None,
                )
            )

        manifest_path = output_dir / "generated_samples.json"
        manifest_path.write_text(
            json.dumps([sample.model_dump(mode="json") for sample in generated_samples], indent=2),
            encoding="utf-8",
        )
        return manifest_path


class DiffusersCommandBuilder:
    def build(self, job: TrainingJob, prepared_dataset: PreparedDataset, gpu_ids: list[int], output_dir: Path) -> list[str]:
        train_data_dir = prepared_dataset.manifest_path.parent.resolve()
        resolved_output_dir = output_dir.resolve()
        examples_script = Path("examples/text_to_image/train_text_to_image_lora.py")
        if shutil.which("accelerate") and examples_script.exists():
            gpu_selector = ",".join(str(gpu_id) for gpu_id in gpu_ids)
            return [
                "accelerate",
                "launch",
                str(examples_script),
                "--pretrained_model_name_or_path",
                job.request.base_model,
                "--train_data_dir",
                str(train_data_dir),
                "--output_dir",
                str(resolved_output_dir),
                "--resolution",
                str(job.request.resolution),
                "--train_batch_size",
                str(job.request.batch_size),
                "--learning_rate",
                str(job.request.learning_rate),
                "--max_train_steps",
                str(job.request.max_steps),
                "--rank",
                str(job.request.rank),
                "--validation_prompt",
                f"photo of {job.request.trigger_word}",
                "--report_to",
                "tensorboard",
                "--gpu_ids",
                gpu_selector,
                "--model_name",
                job.request.model_name,
            ]

        gpu_selector = ",".join(str(gpu_id) for gpu_id in gpu_ids)
        return [
            sys.executable,
            "-m",
            "lora_pipeline.scripts.train_lora_smoke",
            "--pretrained_model_name_or_path",
            job.request.base_model,
            "--train_data_dir",
            str(train_data_dir),
            "--output_dir",
            str(resolved_output_dir),
            "--resolution",
            str(job.request.resolution),
            "--train_batch_size",
            str(job.request.batch_size),
            "--learning_rate",
            str(job.request.learning_rate),
            "--max_train_steps",
            str(job.request.max_steps),
            "--rank",
            str(job.request.rank),
            "--validation_prompt",
            f"photo of {job.request.trigger_word}",
            "--report_to",
            "tensorboard",
            "--gpu_ids",
            gpu_selector,
            "--model_name",
            job.request.model_name,
        ]


class SubprocessLoraTrainer(LoraTrainer):
    def __init__(
        self,
        command_builder: DiffusersCommandBuilder | None = None,
        validation_sample_generator: ValidationSampleGenerator | None = None,
    ) -> None:
        self.command_builder = command_builder or DiffusersCommandBuilder()
        self.validation_sample_generator = validation_sample_generator or ValidationSampleGenerator()

    def run(self, job: TrainingJob, prepared_dataset: PreparedDataset, gpu_ids: list[int], work_dir: Path) -> tuple[TrainingArtifact, TrainingMetrics]:
        output_dir = work_dir / "runs" / job.id / "artifacts"
        output_dir.mkdir(parents=True, exist_ok=True)

        command = self.command_builder.build(job, prepared_dataset, gpu_ids, output_dir)
        executable = shutil.which(command[0])
        if executable is None and not Path(command[0]).exists():
            raise RuntimeError("accelerate is not installed. Install the training stack to run LoRA training.")

        subprocess.run(command, cwd=work_dir, check=True)
        weights_path = output_dir / f"{job.request.model_name}.safetensors"
        if not weights_path.exists():
            raise RuntimeError("Training finished without producing safetensors output.")

        metrics_path = output_dir / "metrics.json"
        if metrics_path.exists():
            metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics = TrainingMetrics(**metrics_payload)
        else:
            metrics = TrainingMetrics(
                clip_score=0.0,
                validation_samples=0,
                train_loss=1.0,
                validation_loss=1.0,
            )
        generated_samples_manifest = output_dir / "generated_samples.json"
        if not generated_samples_manifest.exists():
            generated_samples_manifest = self.validation_sample_generator.generate(
                prepared_dataset,
                output_dir,
                job,
            ) or generated_samples_manifest
        artifact = TrainingArtifact(
            output_dir=output_dir,
            weights_path=weights_path,
            report_path=metrics_path,
            generated_samples_manifest=generated_samples_manifest if generated_samples_manifest.exists() else None,
        )
        return artifact, metrics
