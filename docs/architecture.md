# LoRA Pipeline Architecture

The architecture deliverable is centered on the slide-ready diagram in [docs/diagram.pdf](diagram.pdf).

## Primary Diagram

- Presentation asset: [docs/diagram.pdf](diagram.pdf)
- Companion editable source: the Mermaid diagram below

```mermaid
flowchart LR
    A[User / Dataset Upload] --> B[FastAPI API]
    B --> C[Queue + GPU Scheduler]
    C --> D[Dataset Service]
    C --> E[Subprocess LoRA Trainer]
    D --> F[Manifest + Processed Data]
    E --> G[Weights + Generated Validation Samples]
    G --> H[Evaluation Service]
    H --> I{Quality Gate}
    I -->|Pass| J[Published LoRA Artifact]
    I -->|Fail| K[Rejected Job Report]
```

## Component Legend

| Component | Responsibility | Current implementation |
| --- | --- | --- |
| API | Accept requests and expose job status | `lora_pipeline.app` |
| Repository | Store job state and outputs | `lora_pipeline.repository.InMemoryJobRepository` |
| Scheduler | Enforce FIFO dispatch and GPU slot limits | `lora_pipeline.services.scheduler.SchedulerService` |
| Dataset Service | Validate, preprocess, split, augment, and build manifests | `lora_pipeline.services.data.DatasetService` |
| Trainer | Launch LoRA training and create validation samples | `lora_pipeline.services.training.SubprocessLoraTrainer` |
| Evaluation | Recompute CLIP score when samples exist and apply thresholds | `lora_pipeline.services.evaluation.EvaluationService` |

## Runtime Sequence

1. The client submits a job through `POST /v1/jobs`.
2. The scheduler waits for enough free GPU slots.
3. The dataset service prepares processed train/validation assets.
4. The subprocess trainer produces LoRA weights and validation samples.
5. The evaluation service applies the CLIP-based quality gate.
6. The job ends in `completed`, `rejected`, or `failed`.

## Quality Gate

- `clip_score >= 0.24`
- `validation_samples >= 10`

## Delivery Notes

- Use [docs/diagram.pdf](diagram.pdf) directly in slides.
- Use [docs/technical_spec.md](technical_spec.md) for detailed component, schema, and API definitions.
