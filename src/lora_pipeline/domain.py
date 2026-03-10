from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class JobState(str, Enum):
    queued = "queued"
    preprocessing = "preprocessing"
    training = "training"
    evaluating = "evaluating"
    completed = "completed"
    rejected = "rejected"
    failed = "failed"


class QualityThresholds(BaseModel):
    min_clip_score: float = 0.24
    min_validation_samples: int = 10


class TrainingRequest(BaseModel):
    dataset_path: Path | None = None
    public_dataset: str | None = None
    model_name: str = Field(default="demo-lora")
    trigger_word: str = Field(default="<demo>")
    base_model: str = Field(default="stabilityai/stable-diffusion-xl-base-1.0")
    max_steps: int = Field(default=800, ge=100, le=4000)
    resolution: int = Field(default=1024, ge=256, le=1024)
    learning_rate: float = Field(default=1e-4, gt=0)
    rank: int = Field(default=16, ge=4, le=128)
    batch_size: int = Field(default=1, ge=1, le=16)
    gpus_required: int = Field(default=1, ge=1, le=4)
    quality_thresholds: QualityThresholds = Field(default_factory=QualityThresholds)

    @model_validator(mode="after")
    def validate_data_source(self) -> "TrainingRequest":
        if bool(self.dataset_path) == bool(self.public_dataset):
            raise ValueError("Exactly one of dataset_path or public_dataset must be provided.")
        return self


class PreparedDataset(BaseModel):
    source_type: Literal["local", "public"]
    image_count: int
    train_count: int
    validation_count: int
    manifest_path: Path
    sample_prompts: list[str] = Field(default_factory=list)
    raw_image_count: int = 0
    filtered_image_count: int = 0
    augmented_image_count: int = 0


class TrainingMetrics(BaseModel):
    clip_score: float
    validation_samples: int
    train_loss: float
    validation_loss: float


class GeneratedSample(BaseModel):
    prompt: str
    image_path: Path
    split: Literal["train", "validation"] = "validation"
    source_path: Path | None = None
    is_augmented: bool = False
    augmentation: str | None = None


class PerformanceMetrics(BaseModel):
    queue_wait_seconds: float
    preprocessing_seconds: float
    training_seconds: float
    evaluation_seconds: float
    total_duration_seconds: float


class EvaluationReport(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    metrics: TrainingMetrics


class TrainingArtifact(BaseModel):
    output_dir: Path
    weights_path: Path
    report_path: Path
    generated_samples_manifest: Path | None = None


class ABTestVariant(BaseModel):
    name: str
    clip_score: float
    sample_count: int


class ABTestReport(BaseModel):
    baseline: ABTestVariant
    candidate: ABTestVariant
    winner: Literal["baseline", "candidate", "tie"]
    clip_score_delta: float
    summary: str


class TrainingJob(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    state: JobState = JobState.queued
    request: TrainingRequest
    submitted_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    assigned_gpus: list[int] = Field(default_factory=list)
    prepared_dataset: PreparedDataset | None = None
    metrics: TrainingMetrics | None = None
    artifact: TrainingArtifact | None = None
    evaluation: EvaluationReport | None = None
    performance: PerformanceMetrics | None = None
    error: str | None = None


class QueueSnapshot(BaseModel):
    queued_jobs: list[str]
    running_jobs: list[str]
    free_gpus: list[int]
