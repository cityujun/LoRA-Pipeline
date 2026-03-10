from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Portable subprocess LoRA smoke trainer")
    parser.add_argument("--pretrained_model_name_or_path", required=True)
    parser.add_argument("--train_data_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--resolution", type=int, required=True)
    parser.add_argument("--train_batch_size", type=int, required=True)
    parser.add_argument("--learning_rate", type=float, required=True)
    parser.add_argument("--max_train_steps", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--validation_prompt", required=True)
    parser.add_argument("--gpu_ids", default="0")
    parser.add_argument("--report_to", default="tensorboard")
    parser.add_argument("--model_name", required=True)
    return parser.parse_args()


def render_prompt_image(prompt: str, output_path: Path, resolution: int) -> None:
    seed = sum(ord(char) for char in prompt)
    background = (
        32 + seed % 96,
        64 + (seed * 3) % 128,
        96 + (seed * 7) % 128,
    )
    image = Image.new("RGB", (resolution, resolution), color=background)
    draw = ImageDraw.Draw(image)
    lines = textwrap.wrap(prompt, width=24)[:6]
    y = 32
    for line in lines:
        draw.text((32, y), line, fill=(255, 255, 255))
        y += 28
    image.save(output_path)


def main() -> None:
    args = parse_args()

    train_data_dir = Path(args.train_data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = train_data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validation_entries = [
        entry for entry in manifest.get("entries", []) if entry.get("split") == "validation"
    ]

    weights_path = output_dir / f"{args.model_name}.safetensors"
    weights_path.write_bytes(
        json.dumps(
            {
                "base_model": args.pretrained_model_name_or_path,
                "model_name": args.model_name,
                "rank": args.rank,
                "max_steps": args.max_train_steps,
                "gpu_ids": args.gpu_ids,
            },
            indent=2,
        ).encode("utf-8")
    )

    generated_samples_dir = output_dir / "generated_samples"
    generated_samples_dir.mkdir(parents=True, exist_ok=True)
    generated_samples: list[dict[str, object]] = []
    for index, entry in enumerate(validation_entries):
        prompt = str(entry.get("caption") or args.validation_prompt)
        sample_path = generated_samples_dir / f"sample_{index:04d}.png"
        render_prompt_image(prompt, sample_path, args.resolution)
        generated_samples.append(
            {
                "prompt": prompt,
                "image_path": str(sample_path),
                "split": "validation",
                "source_path": entry.get("source_path"),
                "is_augmented": False,
                "augmentation": None,
            }
        )

    generated_samples_manifest = output_dir / "generated_samples.json"
    generated_samples_manifest.write_text(json.dumps(generated_samples, indent=2), encoding="utf-8")

    metrics = {
        "clip_score": 0.31,
        "validation_samples": len(generated_samples),
        "train_loss": 0.12,
        "validation_loss": 0.14,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
