from __future__ import annotations

import asyncio
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from lora_pipeline.domain import JobState, PerformanceMetrics, QueueSnapshot, TrainingJob, TrainingRequest
from lora_pipeline.repository import InMemoryJobRepository
from lora_pipeline.services.data import DatasetService
from lora_pipeline.services.evaluation import EvaluationService
from lora_pipeline.services.training import LoraTrainer


class QueueCapacityError(RuntimeError):
    pass


class SchedulerService:
    def __init__(
        self,
        repository: InMemoryJobRepository,
        dataset_service: DatasetService,
        training_service: LoraTrainer,
        evaluation_service: EvaluationService,
        gpu_count: int,
        max_queue_size: int,
        work_dir: Path,
    ) -> None:
        self.repository = repository
        self.dataset_service = dataset_service
        self.training_service = training_service
        self.evaluation_service = evaluation_service
        self.gpu_count = gpu_count
        self.max_queue_size = max_queue_size
        self.work_dir = work_dir
        self._queue: deque[str] = deque()
        self._running_jobs: dict[str, list[int]] = {}
        self._busy_gpus: set[int] = set()
        self._lock = asyncio.Lock()
        self._loop_task: asyncio.Task[None] | None = None
        self._job_tasks: set[asyncio.Task[None]] = set()

    async def start(self) -> None:
        if self._loop_task is None:
            self._loop_task = asyncio.create_task(self._dispatch_loop())

    async def stop(self) -> None:
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
        for task in list(self._job_tasks):
            task.cancel()
        if self._job_tasks:
            await asyncio.gather(*self._job_tasks, return_exceptions=True)

    async def submit(self, request: TrainingRequest) -> TrainingJob:
        async with self._lock:
            if len(self._queue) >= self.max_queue_size:
                raise QueueCapacityError("Queue capacity exceeded")
            job = TrainingJob(request=request)
            self.repository.add(job)
            self._queue.append(job.id)
            return job

    async def snapshot(self) -> QueueSnapshot:
        async with self._lock:
            return QueueSnapshot(
                queued_jobs=list(self._queue),
                running_jobs=list(self._running_jobs.keys()),
                free_gpus=[gpu for gpu in range(self.gpu_count) if gpu not in self._busy_gpus],
            )

    async def _dispatch_loop(self) -> None:
        while True:
            await self._dispatch_once()
            await asyncio.sleep(0.05)

    async def _dispatch_once(self) -> None:
        candidate: tuple[str, list[int]] | None = None
        async with self._lock:
            if not self._queue:
                return
            free_gpus = [gpu for gpu in range(self.gpu_count) if gpu not in self._busy_gpus]
            for job_id in list(self._queue):
                job = self.repository.get(job_id)
                if len(free_gpus) >= job.request.gpus_required:
                    gpu_ids = free_gpus[: job.request.gpus_required]
                    self._queue.remove(job_id)
                    self._busy_gpus.update(gpu_ids)
                    self._running_jobs[job_id] = gpu_ids
                    candidate = (job_id, gpu_ids)
                    break

        if candidate is None:
            return

        job_id, gpu_ids = candidate
        task = asyncio.create_task(self._execute_job(job_id, gpu_ids))
        self._job_tasks.add(task)
        task.add_done_callback(self._job_tasks.discard)

    async def _execute_job(self, job_id: str, gpu_ids: list[int]) -> None:
        try:
            await asyncio.to_thread(self._run_pipeline, job_id, gpu_ids)
        finally:
            async with self._lock:
                self._running_jobs.pop(job_id, None)
                for gpu_id in gpu_ids:
                    self._busy_gpus.discard(gpu_id)

    def _run_pipeline(self, job_id: str, gpu_ids: list[int]) -> None:
        job = self.repository.get(job_id)
        try:
            preprocessing_started = time.perf_counter()
            job.state = JobState.preprocessing
            job.started_at = datetime.now(timezone.utc)
            job.assigned_gpus = gpu_ids
            self.repository.update(job)

            prepared_dataset = self.dataset_service.prepare(job.id, job.request)
            preprocessing_seconds = time.perf_counter() - preprocessing_started
            job.prepared_dataset = prepared_dataset
            job.state = JobState.training
            self.repository.update(job)

            training_started = time.perf_counter()
            artifact, metrics = self.training_service.run(job, prepared_dataset, gpu_ids, self.work_dir)
            training_seconds = time.perf_counter() - training_started
            job.artifact = artifact
            job.metrics = metrics
            job.state = JobState.evaluating
            self.repository.update(job)

            evaluation_started = time.perf_counter()
            evaluation = self.evaluation_service.evaluate(
                metrics,
                job.request.quality_thresholds,
                artifact.output_dir,
                artifact=artifact,
            )
            evaluation_seconds = time.perf_counter() - evaluation_started
            job.evaluation = evaluation
            job.metrics = evaluation.metrics
            job.state = JobState.completed if evaluation.passed else JobState.rejected
            job.finished_at = datetime.now(timezone.utc)
            queue_wait_seconds = 0.0
            total_duration_seconds = 0.0
            if job.started_at is not None:
                queue_wait_seconds = (job.started_at - job.submitted_at).total_seconds()
            if job.finished_at is not None and job.started_at is not None:
                total_duration_seconds = (job.finished_at - job.started_at).total_seconds()
            job.performance = PerformanceMetrics(
                queue_wait_seconds=queue_wait_seconds,
                preprocessing_seconds=preprocessing_seconds,
                training_seconds=training_seconds,
                evaluation_seconds=evaluation_seconds,
                total_duration_seconds=total_duration_seconds,
            )
            self.repository.update(job)
        except Exception as exc:
            job.state = JobState.failed
            job.error = str(exc)
            job.finished_at = datetime.now(timezone.utc)
            self.repository.update(job)
