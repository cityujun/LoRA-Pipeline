from __future__ import annotations

from pathlib import Path

from lora_pipeline.domain import GeneratedSample
from lora_pipeline.services.ab_testing import ABTestingService


class StubClipEvaluator:
    def score(self, samples: list[GeneratedSample]) -> float:
        return sum(0.30 if "candidate" in sample.prompt else 0.20 for sample in samples) / len(samples)


def test_ab_testing_selects_candidate() -> None:
    evaluator = StubClipEvaluator()
    service = ABTestingService(evaluator)

    baseline_samples = [
        GeneratedSample(prompt="baseline prompt 1", image_path=Path("baseline_1.png")),
        GeneratedSample(prompt="baseline prompt 2", image_path=Path("baseline_2.png")),
    ]
    candidate_samples = [
        GeneratedSample(prompt="candidate prompt 1", image_path=Path("candidate_1.png")),
        GeneratedSample(prompt="candidate prompt 2", image_path=Path("candidate_2.png")),
    ]

    report = service.compare("baseline", baseline_samples, "candidate", candidate_samples)

    assert report.winner == "candidate"
    assert report.clip_score_delta > 0
    assert report.candidate.sample_count == 2
