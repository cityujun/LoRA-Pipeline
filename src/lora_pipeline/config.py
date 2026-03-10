from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    env: str = Field(default="dev", alias="LORA_PIPELINE_ENV")
    host: str = Field(default="0.0.0.0", alias="LORA_PIPELINE_HOST")
    port: int = Field(default=8000, alias="LORA_PIPELINE_PORT")
    work_dir: Path = Field(default=Path(".workdir"), alias="LORA_PIPELINE_WORK_DIR")
    gpu_count: int = Field(default=2, alias="LORA_PIPELINE_GPU_COUNT")
    max_queue_size: int = Field(default=32, alias="LORA_PIPELINE_MAX_QUEUE_SIZE")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()
