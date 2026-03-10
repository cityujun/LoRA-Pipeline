from __future__ import annotations

from threading import Lock
from typing import Iterable

from lora_pipeline.domain import JobState, TrainingJob


class InMemoryJobRepository:
    def __init__(self) -> None:
        self._jobs: dict[str, TrainingJob] = {}
        self._lock = Lock()

    def add(self, job: TrainingJob) -> TrainingJob:
        with self._lock:
            self._jobs[job.id] = job
            return job

    def get(self, job_id: str) -> TrainingJob:
        with self._lock:
            return self._jobs[job_id]

    def update(self, job: TrainingJob) -> TrainingJob:
        with self._lock:
            self._jobs[job.id] = job
            return job

    def list(self) -> list[TrainingJob]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda item: item.submitted_at)

    def list_by_state(self, *states: JobState) -> Iterable[TrainingJob]:
        selected = set(states)
        with self._lock:
            return [job for job in self._jobs.values() if job.state in selected]
