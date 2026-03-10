from __future__ import annotations

import asyncio
import time
from pathlib import Path

from lora_pipeline.domain import JobState, TrainingArtifact, TrainingMetrics, TrainingRequest
from lora_pipeline.repository import InMemoryJobRepository
from lora_pipeline.services.data import DatasetService
from lora_pipeline.services.evaluation import EvaluationService
from lora_pipeline.services.scheduler import SchedulerService
from lora_pipeline.services.training import LoraTrainer


class SlowTrainer(LoraTrainer):
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0

    def run(self, job, prepared_dataset, gpu_ids, work_dir: Path):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)
        self.active -= 1
        output_dir = work_dir / "runs" / job.id / "artifacts"
        output_dir.mkdir(parents=True, exist_ok=True)
        weights_path = output_dir / f"{job.request.model_name}.safetensors"
        weights_path.write_bytes(b"ok")
        artifact = TrainingArtifact(output_dir=output_dir, weights_path=weights_path, report_path=output_dir / "metrics.json")
        metrics = TrainingMetrics(
            clip_score=0.30,
            validation_samples=20,
            train_loss=0.10,
            validation_loss=0.11,
        )
        return artifact, metrics


async def wait_for_terminal_states(repository: InMemoryJobRepository, total: int) -> None:
    deadline = time.time() + 5
    while time.time() < deadline:
        terminal = [
            job
            for job in repository.list()
            if job.state in {JobState.completed, JobState.rejected, JobState.failed}
        ]
        if len(terminal) == total:
            return
        await asyncio.sleep(0.02)
    raise TimeoutError("jobs did not finish in time")


async def test_scheduler_respects_gpu_capacity(tmp_path: Path) -> None:
    repository = InMemoryJobRepository()
    trainer = SlowTrainer()
    scheduler = SchedulerService(
        repository=repository,
        dataset_service=DatasetService(tmp_path),
        training_service=trainer,
        evaluation_service=EvaluationService(),
        gpu_count=2,
        max_queue_size=10,
        work_dir=tmp_path,
    )
    await scheduler.start()

    try:
        for index in range(3):
            await scheduler.submit(TrainingRequest(public_dataset=f"demo-{index}", model_name=f"job-{index}"))

        await wait_for_terminal_states(repository, total=3)
        assert trainer.max_active <= 2
        assert all(job.state == JobState.completed for job in repository.list())
        assert all(job.performance is not None for job in repository.list())
        assert all(job.performance.total_duration_seconds >= 0 for job in repository.list() if job.performance)
    finally:
        await scheduler.stop()
