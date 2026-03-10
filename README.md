# LoRA Pipeline

A simplified automated LoRA training pipeline for small GPU clusters with 2 to 4 GPUs.

## Overview

This project demonstrates how to build an end-to-end LoRA training workflow that:

- accepts a dataset of 100 to 1000 images,
- validates and prepares the dataset,
- schedules concurrent training jobs under limited GPU capacity,
- runs LoRA training,
- evaluates output quality,
- and only exposes models that pass a minimum quality gate.

The repository is intentionally structured as a lightweight but production-oriented reference implementation.

## Current Features

- FastAPI-based API layer
- In-memory job repository
- FIFO queue with GPU slot scheduling
- Dataset preprocessing, validation, caption generation, split, and augmentation
- Subprocess-based LoRA training integration
- CLIP-score-based quality gate
- Validation sample generation for post-training evaluation
- Basic performance metrics and A/B testing utilities
- Docker-based local deployment
- Unit tests and scheduler benchmark

## Repository Structure

```text
docs/                    # Architecture and technical documentation
benchmarks/              # Performance benchmark scripts
src/lora_pipeline/       # Application source code
tests/                   # Unit tests
Dockerfile               # Container image definition
docker-compose.yml       # Local container orchestration
pyproject.toml           # Python project metadata and dependencies
```

## Documentation

- System diagram: [docs/diagram.pdf](docs/diagram.pdf)
- Architecture notes: [docs/architecture.md](docs/architecture.md)
- Technical specification: [docs/technical_spec.md](docs/technical_spec.md)
- API notes: [docs/api.md](docs/api.md)

## Quick Start

### 1. Create and activate the Conda environment

```bash
conda create -n lora python=3.12
conda activate lora
```

### 2. Install dependencies

```bash
python -m pip install -e '.[dev]'
```

### 3. Start the API

```bash
uvicorn lora_pipeline.app:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open API docs

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## Example Job Request

```json
{
  "public_dataset": "pokemon-blip-demo",
  "model_name": "pokemon-style-lora",
  "trigger_word": "<pokemon-style>",
  "max_steps": 800,
  "resolution": 1024,
  "learning_rate": 0.0001,
  "rank": 16,
  "batch_size": 1,
  "gpus_required": 1
}
```

## Run Tests

```bash
pytest -q
```

## Run Benchmark

```bash
python benchmarks/benchmark_scheduler.py
```

## Implementation Notes

- The pipeline uses the subprocess-based LoRA trainer implementation.
- If an external `accelerate` training script is not present, the pipeline falls back to the built-in portable subprocess smoke trainer so the full workflow can still be exercised locally.
- Validation images are generated from the configured base model when `diffusers` generation dependencies are installed.
- Install real evaluation and generation extras with `pip install -e '.[ml-eval,generation]'`.
- The real training path is designed to integrate with `accelerate`, `diffusers`, and `peft`.

## Repository Hygiene

- Generated caches and local benchmark artifacts are ignored via [.gitignore](.gitignore).
- The canonical technical spec is [docs/technical_spec.md](docs/technical_spec.md).
- The slide-friendly system diagram is [docs/diagram.pdf](docs/diagram.pdf).

## Roadmap

- Replace in-memory repository with PostgreSQL
- Replace in-memory queue with Redis Streams or Kafka
- Add object storage for datasets and artifacts
- Add retry, priority scheduling, and richer observability
- Split API and worker into separate deployable services
