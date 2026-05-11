import torch
from pathlib import Path

from diffusers import StableDiffusionInpaintPipeline
from peft import PeftModel

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INFERENCE_DIR = Path(__file__).resolve().parent

# ==========================================
# DEVICE
# ==========================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)

# ==========================================
# MODEL SETTINGS
# ==========================================

model_id = "runwayml/stable-diffusion-inpainting"

lora_path = PROJECT_ROOT / "training" / "checkpoints" / "flickr8k_lora"

# ==========================================
# LOAD PIPELINE
# ==========================================

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    safety_checker=None,
    requires_safety_checker=False
)

pipe = pipe.to(device)

print("Inpainting pipeline loaded!")

# ==========================================
# LOAD LORA
# ==========================================

pipe.unet = PeftModel.from_pretrained(
    pipe.unet,
    lora_path
)

print("LoRA loaded!")

# ==========================================
# LOAD IMAGE + MASK
# ==========================================

image = Image.open(
    INFERENCE_DIR / "input.jpg"
).convert("RGB")

mask_image = Image.open(
    INFERENCE_DIR / "mask.png"
).convert("L")

image = image.resize((512, 512))
mask_image = mask_image.resize((512, 512))
mask_image = mask_image.point(lambda pixel: 255 if pixel > 127 else 0)

image.save(INFERENCE_DIR / "debug_inpaint_input.png")
mask_image.save(INFERENCE_DIR / "debug_inpaint_mask.png")

print("Input image and mask loaded!")

# ==========================================
# PROMPTS
# ==========================================

prompt = "replace the masked area with a futuristic cyberpunk helmet"

negative_prompt = "blurry, distorted, low quality"

# ==========================================
# RUN INPAINTING
# ==========================================

result = pipe(
    prompt=prompt,
    negative_prompt=negative_prompt,
    image=image,
    mask_image=mask_image,
    guidance_scale=7.5,
    num_inference_steps=30,
    strength=0.99
).images[0]

# ==========================================
# SAVE RESULT
# ==========================================

output_path = INFERENCE_DIR / "inpaint_output.png"

result.save(output_path)

print(f"Inpainted image saved to: {output_path}")
