# Technical Specification: Automated LoRA Training Pipeline

## 1. Document Purpose

This document defines the technical specification for a simplified automated LoRA training pipeline. The system accepts a user dataset of 100 to 1000 images, schedules training jobs on 2 to 4 GPUs under limited capacity, and produces LoRA weights that are eligible for inference only if they pass a minimum quality gate.

The design is intentionally simplified for evaluation and implementation clarity, while preserving the core ideas of a production-grade ML pipeline: data intake, orchestration, training, evaluation, API exposure, testability, and containerized deployment.

## 2. Scope

### 2.1 In Scope

- Dataset intake and validation
- Training job orchestration
- GPU slot-based scheduling
- LoRA training execution
- Post-training evaluation and quality gating
- REST API for submission and job tracking
- Containerized local deployment
- Unit tests and benchmark tests

### 2.2 Out of Scope

- Web frontend
- Multi-node distributed training
- Full MLOps platform capabilities such as experiment registry, feature store, or online serving
- Human-in-the-loop labeling workflows

## 3. System Goals

### 3.1 Functional Goals

- Accept either a local dataset path or a public dataset identifier
- Validate datasets before training starts
- Execute multiple training jobs concurrently within GPU capacity
- Produce LoRA model artifacts and evaluation reports
- Reject models that do not meet quality thresholds

### 3.2 Non-Functional Goals

- Clear separation of responsibilities across components
- Stable subprocess-based training integration with room for external trainer evolution
- Deterministic job state transitions
- Easy observability and future extensibility
- Simple local reproducibility through Docker and tests

## 4. High-Level Architecture

The pipeline consists of the following logical components:

1. `API Layer`
   - Receives client requests and exposes job status endpoints.
2. `Job Repository`
   - Stores job metadata and state transitions.
3. `Queue and Scheduler`
   - Controls concurrency and allocates GPU slots.
4. `Dataset Service`
   - Validates and prepares datasets for training.
5. `LoRA Trainer`
   - Runs training and produces artifacts and metrics.
6. `Evaluation Service`
   - Applies quality thresholds to determine release eligibility.
7. `Artifact Store`
   - Stores weights, manifests, metadata, and evaluation reports.
8. `Observability Layer`
   - Tracks queue length, latency, throughput, and pass/fail rate.

## 5. Detailed Component Descriptions

### 5.1 API Layer

**Responsibility**

- Accept job creation requests
- Provide job listing and job detail retrieval
- Expose queue state and health status

**Design Notes**

- The API is intentionally lightweight
- It performs request validation and hands off long-running work to the scheduler
- It must remain non-blocking for training workloads

**Current Implementation**

- Implemented with FastAPI
- OpenAPI documentation available automatically

**Future Evolution**

- Add authentication and authorization
- Add rate limiting and tenant isolation
- Add idempotency keys for safe retries

### 5.2 Job Repository

**Responsibility**

- Persist job metadata
- Track state, timestamps, assigned GPUs, outputs, and errors
- Provide consistent read/write access to the scheduler and API

**Current Implementation**

- In-memory repository

**Production Recommendation**

- Replace with PostgreSQL or MySQL
- Add indexes on `state`, `submitted_at`, and tenant-related fields

### 5.3 Queue and Scheduler

**Responsibility**

- Hold pending jobs
- Allocate available GPU slots
- Launch preprocessing, training, and evaluation stages

**Scheduling Model**

- FIFO queue
- Resource unit is one GPU slot
- A job starts only when enough free GPUs are available
- Current implementation supports `gpus_required` per job

**Why This Design**

- It is simple and predictable for a 2 to 4 GPU environment
- It makes resource usage explicit
- It provides a straightforward upgrade path to Redis/Kafka-backed workers

### 5.4 Dataset Service

**Responsibility**

- Validate dataset source
- Verify image count constraints
- Scan supported image files
- Compute basic dataset statistics
- Split train/validation subsets
- Generate a manifest for downstream training

**Current Behavior**

- Supports local directory datasets
- Supports a public-dataset placeholder mode for demos and testing

**Production Extensions**

- Object storage ingestion
- Auto-caption generation and cleaning
- Deduplication and near-duplicate filtering
- NSFW and corrupted image filtering
- Resolution normalization and quality scoring

### 5.5 LoRA Trainer

**Responsibility**

- Run the actual LoRA fine-tuning workload
- Bind training execution to allocated GPUs
- Produce model weights and training metrics

**Current Implementation**

- `SubprocessLoraTrainer`: subprocess adapter for external training scripts, followed by validation image generation for CLIP-based evaluation

**Recommended Production Training Stack**

- `diffusers`
- `peft`
- `accelerate`
- `transformers`
- `bitsandbytes`
- `xformers`

### 5.6 Evaluation Service

**Responsibility**

- Compare training metrics with quality thresholds
- Produce pass/fail results and rejection reasons
- Persist an evaluation report

**Quality Gate Value**

- Prevents low-quality or overfit models from being published automatically
- Serves as the final control point in the automated pipeline

### 5.7 Artifact Store

**Responsibility**

- Persist LoRA weights
- Persist manifests, metadata, and evaluation reports
- Provide stable output paths for downstream inference systems

**Typical Outputs**

- `.safetensors`
- `train_metadata.json`
- `evaluation.json`

**Production Recommendation**

- Use S3-compatible object storage such as S3 or MinIO
- Add versioning, checksums, and retention policies

### 5.8 Observability Layer

**Responsibility**

- Measure queue size, wait time, throughput, training outcomes, and quality pass rate
- Support debugging, capacity planning, and SLA monitoring

**Recommended Metrics**

- `job_queue_length`
- `job_wait_seconds`
- `job_turnaround_seconds`
- `training_success_rate`
- `quality_gate_pass_rate`

## 6. API Specifications

### 6.1 `GET /health`

**Purpose**

Returns the service health status.

**Response**

```json
{
  "status": "ok"
}
```

**Status Codes**

- `200 OK`

### 6.2 `POST /v1/jobs`

**Purpose**

Creates a new LoRA training job.

**Request Body**

```json
{
  "public_dataset": "pokemon-blip-demo",
  "model_name": "pokemon-style-lora",
  "trigger_word": "<pokemon-style>",
  "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
  "max_steps": 800,
  "resolution": 1024,
  "learning_rate": 0.0001,
  "rank": 16,
  "batch_size": 1,
  "gpus_required": 1,
  "quality_thresholds": {
    "min_clip_score": 0.24,
    "min_validation_samples": 10
  }
}
```

**Validation Rules**

- Exactly one of `dataset_path` or `public_dataset` must be provided
- `max_steps` must be between 100 and 4000
- `resolution` must be between 256 and 1024
- `rank` must be between 4 and 128
- `batch_size` must be between 1 and 16
- `gpus_required` must be between 1 and 4

**Response**

Returns the created job object in initial `queued` state.

**Status Codes**

- `202 Accepted`
- `422 Unprocessable Entity` for schema validation errors
- `429 Too Many Requests` when queue capacity is exceeded

### 6.3 `GET /v1/jobs`

**Purpose**

Returns all jobs currently known to the system.

**Response**

- Array of `TrainingJob`

**Status Codes**

- `200 OK`

### 6.4 `GET /v1/jobs/{job_id}`

**Purpose**

Returns detailed information about a single job.

**Response**

- `TrainingJob`

**Status Codes**

- `200 OK`
- `404 Not Found` if the job does not exist

### 6.5 `GET /v1/queue`

**Purpose**

Returns a queue snapshot showing pending jobs, running jobs, and free GPUs.

**Response**

```json
{
  "queued_jobs": ["job-a", "job-b"],
  "running_jobs": ["job-c"],
  "free_gpus": [1, 2]
}
```

**Status Codes**

- `200 OK`

## 7. Data Models and Schemas

### 7.1 `QualityThresholds`

```json
{
  "min_clip_score": 0.24,
  "min_validation_samples": 10
}
```

**Fields**

- `min_clip_score: float`
- `min_validation_samples: int`

### 7.2 `TrainingRequest`

```json
{
  "dataset_path": "/data/images",
  "public_dataset": null,
  "model_name": "demo-lora",
  "trigger_word": "<demo>",
  "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
  "max_steps": 800,
  "resolution": 1024,
  "learning_rate": 0.0001,
  "rank": 16,
  "batch_size": 1,
  "gpus_required": 1,
  "quality_thresholds": {
    "min_clip_score": 0.24,
    "min_validation_samples": 10
  }
}
```

**Key Constraints**

- Exactly one dataset source must be provided
- Hyperparameters are bounded to safe defaults

### 7.3 `PreparedDataset`

```json
{
  "source_type": "local",
  "image_count": 120,
  "train_count": 108,
  "validation_count": 12,
  "manifest_path": "/workdir/runs/job-1/data/manifest.json",
  "sample_prompts": [
    "portrait of <demo> subject",
    "studio lighting, detailed"
  ]
}
```

**Fields**

- `source_type: "local" | "public"`
- `image_count: int`
- `train_count: int`
- `validation_count: int`
- `manifest_path: Path`
- `sample_prompts: list[str]`

### 7.4 `TrainingMetrics`

```json
{
  "clip_score": 0.29,
  "validation_samples": 20,
  "train_loss": 0.11,
  "validation_loss": 0.13
}
```

### 7.5 `EvaluationReport`

```json
{
  "passed": true,
  "reasons": [],
  "metrics": {
    "clip_score": 0.29,
    "validation_samples": 20,
    "train_loss": 0.11,
    "validation_loss": 0.13
  }
}
```

### 7.6 `TrainingArtifact`

```json
{
  "output_dir": "/workdir/runs/job-1/artifacts",
  "weights_path": "/workdir/runs/job-1/artifacts/demo-lora.safetensors",
  "report_path": "/workdir/runs/job-1/artifacts/evaluation.json"
}
```

### 7.7 `TrainingJob`

```json
{
  "id": "job-123",
  "state": "queued",
  "request": {
    "public_dataset": "pokemon-blip-demo",
    "model_name": "pokemon-style-lora"
  },
  "submitted_at": "2026-03-10T12:00:00Z",
  "started_at": null,
  "finished_at": null,
  "assigned_gpus": [],
  "prepared_dataset": null,
  "metrics": null,
  "artifact": null,
  "evaluation": null,
  "error": null
}
```

### 7.8 `QueueSnapshot`

```json
{
  "queued_jobs": ["job-a", "job-b"],
  "running_jobs": ["job-c"],
  "free_gpus": [1, 2]
}
```

## 8. Error Handling Strategies

### 8.1 Validation Errors

**Examples**

- Missing both `dataset_path` and `public_dataset`
- Providing both dataset sources at the same time
- Invalid hyperparameter ranges
- Dataset image count outside 100 to 1000

**Strategy**

- Reject request early
- Return `422 Unprocessable Entity` for API schema issues
- Return clear validation messages
- Keep invalid jobs out of the execution queue

### 8.2 Queue Capacity Errors

**Scenario**

- The scheduler queue is full

**Strategy**

- Reject job submission with `429 Too Many Requests`
- Provide an explicit error message such as `Queue capacity exceeded`
- Optionally expose retry-after semantics in future versions

### 8.3 Training Runtime Errors

**Examples**

- Training executable not installed
- External subprocess failure
- Missing expected output artifacts
- Corrupted dataset during execution

**Strategy**

- Catch exceptions in the scheduler execution path
- Mark the job state as `failed`
- Persist the error message in the job record
- Preserve partial artifacts when useful for debugging

### 8.4 Evaluation Failures

**Scenario**

- Training finishes but quality thresholds are not met

**Strategy**

- Mark the job as `rejected`, not `failed`
- Persist rejection reasons in the evaluation report
- Prevent model publication for rejected jobs

### 8.5 Repository and Persistence Errors

**Scenario**

- Metadata persistence failure
- Artifact write failure

**Strategy**

- Fail fast and mark the job as `failed`
- Log write path and operation context
- In production, add retry for transient storage issues

### 8.6 Observability and Diagnostics

**Strategy**

- Emit structured logs for submission, dispatch, start, finish, rejection, and failure
- Track queue and turnaround metrics
- Preserve timestamps for root-cause analysis

## 9. State Machine

The job state machine is:

`queued -> preprocessing -> training -> evaluating -> completed | rejected | failed`

### State Semantics

- `queued`: job accepted and waiting for GPU resources
- `preprocessing`: dataset is being validated and prepared
- `training`: LoRA training is running
- `evaluating`: metrics are being checked against thresholds
- `completed`: training succeeded and passed quality gate
- `rejected`: training succeeded but failed quality gate
- `failed`: system or runtime failure occurred

## 10. Quality Gate Specification

Default thresholds:

- `clip_score >= 0.24`
- `validation_samples >= 10`

These thresholds should be configurable by workload type, tenant, or model family in future versions.

## 11. Deployment Specification

### 11.1 Development Mode

- FastAPI service in a single container
- Local filesystem artifact storage
- Real subprocess trainer with pipeline-managed validation image generation

### 11.2 Production-Oriented Mode

- Separate API and worker processes
- Database-backed repository
- Redis or Kafka-backed queue
- Object storage for artifacts
- GPU-enabled training containers

## 12. Testing and Benchmarking

### 12.1 Unit Test Coverage

- Dataset boundary validation
- Evaluation pass/fail behavior
- Scheduler concurrency enforcement

### 12.2 Benchmark Coverage

- Simulated batch submission of 32 jobs
- Throughput measurement
- Queue wait time and turnaround time measurement
- Capacity validation under 4-GPU scheduling

## 13. Future Enhancements

- Priority scheduling based on SLA
- Estimated-duration-aware dispatching
- Resume and retry support for failed training jobs
- Real metric collection from validation image generation
- Multi-tenant isolation and quota enforcement
- Production observability with Prometheus and OpenTelemetry
