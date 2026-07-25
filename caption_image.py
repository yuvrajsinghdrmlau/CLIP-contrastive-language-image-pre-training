#!/usr/bin/env python3
"""Generate automatic image captions with a BLIP captioning model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_image(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return Image.open(path).convert("RGB")


def caption_images(
    image_paths: list[Path],
    model_name: str,
    device: str,
    max_new_tokens: int,
) -> list[dict]:
    processor = BlipProcessor.from_pretrained(model_name)
    model = BlipForConditionalGeneration.from_pretrained(model_name).to(device)

    results: list[dict] = []
    for image_path in image_paths:
        image = load_image(image_path)
        inputs = processor(image, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
            )

        caption = processor.decode(output_ids[0], skip_special_tokens=True)
        results.append({"image": str(image_path), "caption": caption})

    return results


def print_results(results: list[dict]) -> None:
    for result in results:
        print(f"\nImage: {result['image']}")
        print(f"Caption: {result['caption']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate captions for images using a BLIP model.",
    )
    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        required=True,
        help="Image paths to caption.",
    )
    parser.add_argument(
        "--model",
        default="Salesforce/blip-image-captioning-base",
        help="Hugging Face image captioning model name.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Device to run on.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=30,
        help="Maximum number of generated caption tokens.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Optional path to save captions as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)

    print(f"Using device: {device}")
    print(f"Using model: {args.model}")

    results = caption_images(
        image_paths=args.images,
        model_name=args.model,
        device=device,
        max_new_tokens=args.max_new_tokens,
    )
    print_results(results)

    if args.json_output:
        args.json_output.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON results to: {args.json_output}")


if __name__ == "__main__":
    main()
