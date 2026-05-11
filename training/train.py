from pathlib import Path
from random import sample
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from diffusers import StableDiffusionPipeline
from training.dataset import load_flickr8k
from training.dataset import create_dataloader

# ==========================================
# DEVICE SETUP
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    print(f"Using device: {device}")

    # ==========================================
    # LOAD MODEL
    # ==========================================

    model_id = "runwayml/stable-diffusion-v1-5"

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id
    )

    pipe = pipe.to(device)

    # ==========================================
    # LOAD DATASET
    # ==========================================

    train_dataset, val_dataset, test_dataset = load_flickr8k()
    train_loader = create_dataloader(train_dataset, batch_size=1)
    sample = next(iter(train_loader))
    print(sample.keys())
    print(sample["input_ids"].shape)
    print(sample["pixel_values"].shape)
    print(sample["caption"])

    print(f"Training samples: {len(train_dataset)}")

    # ==========================================
    # SIMPLE TEST GENERATION
    # ==========================================

    prompt = "a dog running in a park"

    image = pipe(prompt).images[0]

    image.save("test_output.png")

    print("Test image generated!")


if __name__ == "__main__":
    main()
