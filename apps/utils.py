import torch

from diffusers import (
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionPipeline,
)
from peft import PeftModel

# ──────────────────────────────────────────────
# DEVICE
# ──────────────────────────────────────────────

device = "cuda" if torch.cuda.is_available() else "cpu"

# ──────────────────────────────────────────────
# MODEL PATHS
# ──────────────────────────────────────────────

BASE_MODEL_ID    = "runwayml/stable-diffusion-v1-5"
INPAINT_MODEL_ID = "runwayml/stable-diffusion-inpainting"

LORA_PATH = "training/checkpoints/flickr8k_lora"


def _dtype():
    return torch.float16 if device == "cuda" else torch.float32


def apply_lora(pipe):
    """Attach a PEFT LoRA adapter to the pipeline's UNet."""
    pipe.unet = PeftModel.from_pretrained(pipe.unet, LORA_PATH)
    return pipe


def _enable_optimizations(pipe):
    """
    Apply memory / speed optimizations when available.
    Safe to call even when packages are absent.
    """
    # Attention slicing saves VRAM at a small speed cost
    try:
        pipe.enable_attention_slicing()
    except Exception:
        pass

    # xFormers memory-efficient attention (optional)
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    return pipe


# ──────────────────────────────────────────────
# LOAD BASE PIPELINES
# ──────────────────────────────────────────────

def load_base_pipeline() -> StableDiffusionPipeline:
    pipe = StableDiffusionPipeline.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=_dtype(),
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe = _enable_optimizations(pipe)
    return pipe


def load_img2img_pipeline() -> StableDiffusionImg2ImgPipeline:
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=_dtype(),
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe = _enable_optimizations(pipe)
    return pipe


def load_inpaint_pipeline() -> StableDiffusionInpaintPipeline:
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        INPAINT_MODEL_ID,
        torch_dtype=_dtype(),
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe = _enable_optimizations(pipe)
    return pipe


# ──────────────────────────────────────────────
# LOAD LORA PIPELINES
# ──────────────────────────────────────────────

def load_lora_pipeline() -> StableDiffusionPipeline:
    pipe = load_base_pipeline()
    pipe = apply_lora(pipe)
    return pipe


def load_lora_img2img_pipeline() -> StableDiffusionImg2ImgPipeline:
    pipe = load_img2img_pipeline()
    pipe = apply_lora(pipe)
    return pipe


def load_lora_inpaint_pipeline() -> StableDiffusionInpaintPipeline:
    pipe = load_inpaint_pipeline()
    pipe = apply_lora(pipe)
    return pipe


# ──────────────────────────────────────────────
# GENERATE IMAGE  (text-to-image)
# ──────────────────────────────────────────────

def generate_image(
    pipe: StableDiffusionPipeline,
    prompt: str,
    negative_prompt: str,
    steps: int,
    guidance_scale: float,
    seed: int,
):
    """
    Generate an image from a text prompt.

    Notes
    -----
    - We use `torch.Generator` scoped to the correct device so the seed works
      on both CPU and CUDA.
    - A richer default negative prompt is included upstream (in the UI), but
      we guard here too so callers that skip it still get reasonable output.
    """
    if not negative_prompt:
        negative_prompt = "blurry, distorted, low quality, watermark, text, ugly, deformed"

    generator = torch.Generator(device=device).manual_seed(int(seed))

    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance_scale),
        generator=generator,
    ).images[0]

    return image