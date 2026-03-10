# API Notes

Available after the service starts:

- Swagger UI: `/docs`
- ReDoc: `/redoc`

## 1. Health Check

### `GET /health`

Response:

```json
{"status": "ok"}
```

## 2. Create Training Job

### `POST /v1/jobs`

Example request body:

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

Response: `202 Accepted`

## 3. List Jobs

### `GET /v1/jobs`

Returns all jobs currently known to the service.

## 4. Get One Job

### `GET /v1/jobs/{job_id}`

Returns the full job record, including training outputs, evaluation results, and any error message.

## 5. Get Queue Snapshot

### `GET /v1/queue`

Response:

```json
{
  "queued_jobs": ["job-a", "job-b"],
  "running_jobs": ["job-c"],
  "free_gpus": [1, 2]
}
```
