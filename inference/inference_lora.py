import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import torch
from diffusers import StableDiffusionPipeline
from peft import PeftModel


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora-path", type=str, default="training/checkpoints/flickr8k_lora")
    parser.add_argument("--prompt", type=str, default="a dog running through a grassy field")
    parser.add_argument("--output", type=str, default="inference/lora_generated.png")
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    return parser.parse_args()


args = parse_args()

# ==========================================
# DEVICE
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)

# ==========================================
# MODEL PATHS
# ==========================================

base_model_id = "runwayml/stable-diffusion-v1-5"

lora_path = args.lora_path

# ==========================================
# LOAD BASE MODEL
# ==========================================

pipe = StableDiffusionPipeline.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)

pipe = pipe.to(device)

print("Base model loaded!")

# ==========================================
# LOAD LORA
# ==========================================

pipe.unet = PeftModel.from_pretrained(
    pipe.unet,
    lora_path
)

print("LoRA weights loaded!")

# ==========================================
# GENERATION SETTINGS
# ==========================================

prompt = args.prompt

negative_prompt = "blurry, distorted, low quality"

# ==========================================
# GENERATE IMAGE
# ==========================================

image = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=args.num_inference_steps,
    guidance_scale=args.guidance_scale
).images[0]

# ==========================================
# SAVE
# ==========================================

output_path = args.output

image.save(output_path)

print(f"Image saved to: {output_path}")
