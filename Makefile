.PHONY: install dev test benchmark run

install:
	python -m pip install -e .[dev]

dev:
	uvicorn lora_pipeline.app:app --reload --host 0.0.0.0 --port 8000

test:
	pytest -q

benchmark:
	python benchmarks/benchmark_scheduler.py

run:
	uvicorn lora_pipeline.app:app --host 0.0.0.0 --port 8000
