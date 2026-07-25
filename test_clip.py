#!/usr/bin/env python3
"""Test a CLIP model by matching images against text labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor


DEFAULT_LABELS = [
    "a red square",
    "a blue circle",
    "a green triangle",
]


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_sample_images(sample_dir: Path) -> list[Path]:
    sample_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("red_square.png", "square", "red"),
        ("blue_circle.png", "circle", "blue"),
        ("green_triangle.png", "triangle", "green"),
    ]

    paths: list[Path] = []
    for filename, shape, color in specs:
        path = sample_dir / filename
        image = Image.new("RGB", (256, 256), "white")
        draw = ImageDraw.Draw(image)

        if shape == "square":
            draw.rectangle((64, 64, 192, 192), fill=color)
        elif shape == "circle":
            draw.ellipse((64, 64, 192, 192), fill=color)
        elif shape == "triangle":
            draw.polygon([(128, 48), (48, 208), (208, 208)], fill=color)

        image.save(path)
        paths.append(path)

    return paths


def load_images(paths: Iterable[Path]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        images.append(Image.open(path).convert("RGB"))
    return images


def run_clip(
    image_paths: list[Path],
    labels: list[str],
    model_name: str,
    device: str,
    top_k: int,
) -> list[dict]:
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    images = load_images(image_paths)

    inputs = processor(
        text=labels,
        images=images,
        return_tensors="pt",
        padding=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = outputs.logits_per_image.softmax(dim=1)

    k = min(top_k, len(labels))
    results: list[dict] = []
    for image_path, scores in zip(image_paths, probabilities):
        values, indices = scores.topk(k)
        matches = [
            {
                "label": labels[index.item()],
                "score": round(value.item(), 6),
                "percent": round(value.item() * 100, 2),
            }
            for value, index in zip(values, indices)
        ]
        results.append(
            {
                "image": str(image_path),
                "best_match": matches[0]["label"],
                "matches": matches,
            }
        )

    return results


def print_results(results: list[dict]) -> None:
    for result in results:
        print(f"\nImage: {result['image']}")
        print(f"Best match: {result['best_match']}")
        print("Scores:")
        for match in result["matches"]:
            print(f"  {match['label']:<24} {match['percent']:>6.2f}%")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a CLIP image-text matching test.",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        help="Image paths to test.",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=DEFAULT_LABELS,
        help="Text labels/prompts to compare against each image.",
    )
    parser.add_argument(
        "--model",
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Device to run on.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top matches to print.",
    )
    parser.add_argument(
        "--make-samples",
        action="store_true",
        help="Create sample images and test them.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Optional path to save results as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    image_paths = args.images
    if args.make_samples:
        image_paths = make_sample_images(Path("samples"))

    if not image_paths:
        raise SystemExit(
            "No images provided. Use --make-samples or pass --images image.jpg"
        )

    device = choose_device(args.device)
    print(f"Using device: {device}")
    print(f"Using model: {args.model}")

    results = run_clip(
        image_paths=image_paths,
        labels=args.labels,
        model_name=args.model,
        device=device,
        top_k=args.top_k,
    )
    print_results(results)

    if args.json_output:
        args.json_output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON results to: {args.json_output}")


if __name__ == "__main__":
    main()

