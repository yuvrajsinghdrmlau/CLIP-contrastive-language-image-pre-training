# CLIP Model Test


This project gives you a ready-to-run CLIP test workflow. It loads a CLIP model, compares one or more images against text labels, and prints the best matching label with confidence scores.

## 1. Create a Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

The first run downloads the CLIP model from Hugging Face. After that, it can use the cached model.

## 3. Quick test with generated sample images

```bash
python test_clip.py --make-samples
```

Expected output will look like this:

```text
Image: samples/red_square.png
Best match: a red square
Scores:
  a red square   99.90%
  a blue circle   0.08%
  a green triangle 0.02%
```

## 4. Test your own image

Put an image in this folder, then run:

```bash
python test_clip.py --images path/to/image.jpg --labels "a cat" "a dog" "a car"
```

You can test multiple images:

```bash
python test_clip.py \
  --images image1.jpg image2.jpg \
  --labels "a person" "a laptop" "a cup of coffee"
```

## 5. Save output to JSON

```bash
python test_clip.py \
  --images path/to/image.jpg \
  --labels "a cat" "a dog" "a car" \
  --json-output results.json
```

## Useful options

```text
--model          Hugging Face CLIP model name
--device         auto, cpu, cuda, or mps
--top-k          Number of highest labels to show
--make-samples   Create simple sample images and test them
--json-output    Save full results as JSON
```

Default model:

```text
openai/clip-vit-base-patch32
```

