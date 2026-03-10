from __future__ import annotations

import json
from pathlib import Path

from lora_pipeline.domain import GeneratedSample, QualityThresholds, TrainingArtifact, TrainingMetrics
from lora_pipeline.services.evaluation import EvaluationService


class FixedClipEvaluator:
    def __init__(self, score: float) -> None:
        self._score = score

    def score(self, samples: list[GeneratedSample]) -> float:
        return self._score


def test_quality_gate_passes(tmp_path) -> None:
    service = EvaluationService()
    metrics = TrainingMetrics(
        clip_score=0.29,
        validation_samples=20,
        train_loss=0.11,
        validation_loss=0.13,
    )

    report = service.evaluate(metrics, QualityThresholds(), tmp_path)

    assert report.passed is True
    assert report.reasons == []


def test_quality_gate_rejects(tmp_path) -> None:
    service = EvaluationService()
    metrics = TrainingMetrics(
        clip_score=0.12,
        validation_samples=4,
        train_loss=0.20,
        validation_loss=0.45,
    )

    report = service.evaluate(metrics, QualityThresholds(), tmp_path)

    assert report.passed is False
    assert len(report.reasons) == 2


def test_quality_gate_uses_clip_evaluator_when_samples_exist(tmp_path: Path) -> None:
    samples_manifest = tmp_path / "generated_samples.json"
    sample_image = tmp_path / "sample.png"
    sample_image.write_bytes(b"not-used-in-test")
    samples_manifest.write_text(
        json.dumps(
            [
                GeneratedSample(
                    prompt=f"photo of <demo> #{index}",
                    image_path=sample_image,
                    split="validation",
                ).model_dump(mode="json")
                for index in range(10)
            ],
            indent=2,
        ),
        encoding="utf-8",
    )

    artifact = TrainingArtifact(
        output_dir=tmp_path,
        weights_path=tmp_path / "weights.safetensors",
        report_path=tmp_path / "metrics.json",
        generated_samples_manifest=samples_manifest,
    )
    service = EvaluationService(clip_evaluator=FixedClipEvaluator(score=0.31))
    metrics = TrainingMetrics(
        clip_score=0.05,
        validation_samples=20,
        train_loss=0.11,
        validation_loss=0.13,
    )

    report = service.evaluate(metrics, QualityThresholds(), tmp_path, artifact=artifact)

    assert report.passed is True
    assert report.metrics.clip_score == 0.31
    assert report.metrics.validation_samples == 10
