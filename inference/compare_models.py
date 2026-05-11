import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import torch

from diffusers import StableDiffusionPipeline
from peft import PeftModel

# ==========================================
# SETTINGS
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)

base_model_id = "runwayml/stable-diffusion-v1-5"

lora_path = "training/checkpoints/flickr8k_lora"

output_dir = "inference/comparisons"

os.makedirs(output_dir, exist_ok=True)

# ==========================================
# TEST PROMPTS
# ==========================================

prompts = [
    "a dog running through grass",
    "a child playing with a soccer ball",
    "a man riding a bicycle on a city street",
    "two dogs playing in a park"
]

# ==========================================
# LOAD BASE MODEL
# ==========================================

print("Loading base model...")

base_pipe = StableDiffusionPipeline.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)

base_pipe = base_pipe.to(device)

# ==========================================
# GENERATE BASE IMAGES
# ==========================================

print("Generating BASE images...")

for i, prompt in enumerate(prompts):

    image = base_pipe(
        prompt,
        num_inference_steps=30,
        guidance_scale=7.5
    ).images[0]

    image.save(
        f"{output_dir}/base_{i+1}.png"
    )

    print(f"Saved base_{i+1}.png")

# ==========================================
# LOAD LORA
# ==========================================

print("Loading LoRA weights...")

base_pipe.unet = PeftModel.from_pretrained(
    base_pipe.unet,
    lora_path
)

print("Generating LORA images...")

# ==========================================
# GENERATE LORA IMAGES
# ==========================================

for i, prompt in enumerate(prompts):

    image = base_pipe(
        prompt,
        num_inference_steps=30,
        guidance_scale=7.5
    ).images[0]

    image.save(
        f"{output_dir}/lora_{i+1}.png"
    )

    print(f"Saved lora_{i+1}.png")

print("Comparison generation completed!")