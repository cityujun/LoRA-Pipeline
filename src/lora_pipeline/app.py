from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException

from lora_pipeline.config import settings
from lora_pipeline.domain import TrainingJob, TrainingRequest
from lora_pipeline.repository import InMemoryJobRepository
from lora_pipeline.services.clip_scoring import ClipScoreEvaluator
from lora_pipeline.services.data import DatasetService
from lora_pipeline.services.evaluation import EvaluationService
from lora_pipeline.services.scheduler import QueueCapacityError, SchedulerService
from lora_pipeline.services.training import SubprocessLoraTrainer


@dataclass
class Container:
    repository: InMemoryJobRepository
    scheduler: SchedulerService


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.work_dir.mkdir(parents=True, exist_ok=True)
    repository = InMemoryJobRepository()
    trainer = SubprocessLoraTrainer()
    scheduler = SchedulerService(
        repository=repository,
        dataset_service=DatasetService(settings.work_dir),
        training_service=trainer,
        evaluation_service=EvaluationService(clip_evaluator=ClipScoreEvaluator()),
        gpu_count=settings.gpu_count,
        max_queue_size=settings.max_queue_size,
        work_dir=settings.work_dir,
    )
    await scheduler.start()
    app.state.container = Container(repository=repository, scheduler=scheduler)
    yield
    await scheduler.stop()


app = FastAPI(
    title="LoRA Training Pipeline",
    version="0.1.0",
    description="Simplified API for dataset intake, scheduling, training and quality-gated LoRA exports.",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/jobs", response_model=TrainingJob, status_code=202)
async def create_job(request: TrainingRequest) -> TrainingJob:
    scheduler: SchedulerService = app.state.container.scheduler
    try:
        return await scheduler.submit(request)
    except QueueCapacityError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc


@app.get("/v1/jobs", response_model=list[TrainingJob])
async def list_jobs() -> list[TrainingJob]:
    repository: InMemoryJobRepository = app.state.container.repository
    return repository.list()


@app.get("/v1/jobs/{job_id}", response_model=TrainingJob)
async def get_job(job_id: str) -> TrainingJob:
    repository: InMemoryJobRepository = app.state.container.repository
    try:
        return repository.get(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc


@app.get("/v1/queue")
async def get_queue_snapshot() -> dict:
    scheduler: SchedulerService = app.state.container.scheduler
    snapshot = await scheduler.snapshot()
    return snapshot.model_dump(mode="json")
