from __future__ import annotations

import json
from pathlib import Path

from lora_pipeline.domain import EvaluationReport, GeneratedSample, QualityThresholds, TrainingArtifact, TrainingMetrics
from lora_pipeline.services.clip_scoring import ClipScoreBackendUnavailableError, ClipScoreEvaluatorProtocol


class EvaluationService:
    def __init__(self, clip_evaluator: ClipScoreEvaluatorProtocol | None = None) -> None:
        self.clip_evaluator = clip_evaluator

    def evaluate(
        self,
        metrics: TrainingMetrics,
        thresholds: QualityThresholds,
        output_dir: Path,
        artifact: TrainingArtifact | None = None,
    ) -> EvaluationReport:
        effective_metrics = self._refresh_metrics(metrics, artifact)
        reasons: list[str] = []
        if effective_metrics.clip_score < thresholds.min_clip_score:
            reasons.append(
                f"clip_score {effective_metrics.clip_score:.3f} < minimum {thresholds.min_clip_score:.3f}"
            )
        if effective_metrics.validation_samples < thresholds.min_validation_samples:
            reasons.append(
                f"validation_samples {effective_metrics.validation_samples} < minimum {thresholds.min_validation_samples}"
            )

        report = EvaluationReport(passed=not reasons, reasons=reasons, metrics=effective_metrics)
        report_path = output_dir / "evaluation.json"
        report_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
        return report

    def _refresh_metrics(
        self,
        metrics: TrainingMetrics,
        artifact: TrainingArtifact | None,
    ) -> TrainingMetrics:
        if self.clip_evaluator is None or artifact is None or artifact.generated_samples_manifest is None:
            return metrics
        if not artifact.generated_samples_manifest.exists():
            return metrics

        samples = self._load_generated_samples(artifact.generated_samples_manifest)
        if not samples:
            return metrics

        try:
            clip_score = self.clip_evaluator.score(samples)
        except ClipScoreBackendUnavailableError:
            return metrics

        return TrainingMetrics(
            clip_score=clip_score,
            validation_samples=len(samples),
            train_loss=metrics.train_loss,
            validation_loss=metrics.validation_loss,
        )

    def _load_generated_samples(self, manifest_path: Path) -> list[GeneratedSample]:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [GeneratedSample(**item) for item in payload]
