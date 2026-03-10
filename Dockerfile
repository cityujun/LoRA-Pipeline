FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY docs ./docs
COPY tests ./tests
COPY benchmarks ./benchmarks

RUN pip install --no-cache-dir -e .[dev]

EXPOSE 8000

CMD ["uvicorn", "lora_pipeline.app:app", "--host", "0.0.0.0", "--port", "8000"]
