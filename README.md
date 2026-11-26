# CLIP Model Test


This project gives you a ready-to-run CLIP test workflow. It loads a CLIP model, compares one or more images against text labels, and prints the best matching label with confidence scores. it is multimodel

## 1. Create a Python environment

```bash  --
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
.venv/bin/python3 test_clip.py --make-samples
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
.venv/bin/python3 test_clip.py --images path/to/image.jpg --labels "a cat" "a dog" "a car"
```

You can test multiple images:

```bash
.venv/bin/python3 test_clip.py \
  --images image1.jpg image2.jpg \
  --labels "a person" "a laptop" "a cup of coffee"
```

## 5. Save output to JSON

```bash
.venv/bin/python3 test_clip.py \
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


## 6. Generate Automatic Captions

CLIP needs labels because it compares an image with text options. If you want the computer to describe an image without giving labels, use the caption script:

```bash
.venv/bin/python3 caption_image.py --images pic1.jpg
```

Example output:

```text
Image: pic1.jpg
Caption: a man standing on a football field
```

For multiple images:

```bash
.venv/bin/python3 caption_image.py --images pic1.jpg m1.jpeg i2.jpeg
```

Save captions to JSON:

```bash
.venv/bin/python3 caption_image.py --images pic1.jpg --json-output captions.json
```

Default caption model:

```text
Salesforce/blip-image-captioning-base
```

Important: captioning models describe the image. They may say "a football player" but may not identify a specific person such as "Lionel Messi". Specific person identification is a separate face/person recognition task.
