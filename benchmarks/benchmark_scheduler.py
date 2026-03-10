from __future__ import annotations

import asyncio
import statistics
import time
from pathlib import Path

from lora_pipeline.domain import JobState, TrainingArtifact, TrainingMetrics, TrainingRequest
from lora_pipeline.repository import InMemoryJobRepository
from lora_pipeline.services.data import DatasetService
from lora_pipeline.services.evaluation import EvaluationService
from lora_pipeline.services.scheduler import SchedulerService
from lora_pipeline.services.training import LoraTrainer


class BenchmarkTrainer(LoraTrainer):
    def __init__(self, duration_seconds: float = 0.05) -> None:
        self.duration_seconds = duration_seconds

    def run(self, job, prepared_dataset, gpu_ids, work_dir: Path):
        time.sleep(self.duration_seconds)
        output_dir = work_dir / "runs" / job.id / "artifacts"
        output_dir.mkdir(parents=True, exist_ok=True)
        weights_path = output_dir / f"{job.request.model_name}.safetensors"
        weights_path.write_bytes(b"benchmark")
        artifact = TrainingArtifact(output_dir=output_dir, weights_path=weights_path, report_path=output_dir / "metrics.json")
        metrics = TrainingMetrics(
            clip_score=0.31,
            validation_samples=20,
            train_loss=0.10,
            validation_loss=0.12,
        )
        return artifact, metrics


async def main() -> None:
    work_dir = Path(".benchmark-workdir")
    repository = InMemoryJobRepository()
    scheduler = SchedulerService(
        repository=repository,
        dataset_service=DatasetService(work_dir),
        training_service=BenchmarkTrainer(),
        evaluation_service=EvaluationService(),
        gpu_count=4,
        max_queue_size=64,
        work_dir=work_dir,
    )
    await scheduler.start()
    started = time.perf_counter()

    submission_times: dict[str, float] = {}
    for index in range(32):
        job = await scheduler.submit(TrainingRequest(public_dataset="pokemon-blip-demo", model_name=f"bench-{index}"))
        submission_times[job.id] = time.time()

    while True:
        jobs = repository.list()
        if len(jobs) == 32 and all(job.state in {JobState.completed, JobState.rejected, JobState.failed} for job in jobs):
            break
        await asyncio.sleep(0.02)

    elapsed = time.perf_counter() - started
    wait_times = []
    turnaround_times = []
    for job in repository.list():
        if job.started_at and job.finished_at:
            wait_times.append(job.started_at.timestamp() - submission_times[job.id])
            turnaround_times.append(job.finished_at.timestamp() - submission_times[job.id])

    print("Benchmark summary")
    print(f"jobs: {len(repository.list())}")
    print(f"elapsed_seconds: {elapsed:.3f}")
    print(f"throughput_jobs_per_second: {len(repository.list()) / elapsed:.2f}")
    print(f"wait_p50: {statistics.quantiles(wait_times, n=2)[0]:.3f}")
    print(f"wait_p95: {statistics.quantiles(wait_times, n=20)[18]:.3f}")
    print(f"turnaround_p50: {statistics.quantiles(turnaround_times, n=2)[0]:.3f}")
    print(f"turnaround_p95: {statistics.quantiles(turnaround_times, n=20)[18]:.3f}")

    await scheduler.stop()


if __name__ == "__main__":
    asyncio.run(main())
