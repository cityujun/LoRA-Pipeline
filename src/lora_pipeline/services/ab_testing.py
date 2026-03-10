from __future__ import annotations

from lora_pipeline.domain import ABTestReport, ABTestVariant, GeneratedSample
from lora_pipeline.services.clip_scoring import ClipScoreEvaluatorProtocol


class ABTestingService:
    def __init__(self, clip_evaluator: ClipScoreEvaluatorProtocol) -> None:
        self.clip_evaluator = clip_evaluator

    def compare(
        self,
        baseline_name: str,
        baseline_samples: list[GeneratedSample],
        candidate_name: str,
        candidate_samples: list[GeneratedSample],
    ) -> ABTestReport:
        baseline_score = self.clip_evaluator.score(baseline_samples)
        candidate_score = self.clip_evaluator.score(candidate_samples)
        delta = candidate_score - baseline_score

        if delta > 1e-6:
            winner = "candidate"
        elif delta < -1e-6:
            winner = "baseline"
        else:
            winner = "tie"

        summary = (
            f"{candidate_name} vs {baseline_name}: clip delta={delta:.4f}, winner={winner}"
        )
        return ABTestReport(
            baseline=ABTestVariant(
                name=baseline_name,
                clip_score=baseline_score,
                sample_count=len(baseline_samples),
            ),
            candidate=ABTestVariant(
                name=candidate_name,
                clip_score=candidate_score,
                sample_count=len(candidate_samples),
            ),
            winner=winner,
            clip_score_delta=delta,
            summary=summary,
        )
