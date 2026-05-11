import argparse
from pathlib import Path

import torch

from diffusers import StableDiffusionImg2ImgPipeline
from peft import PeftModel

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INFERENCE_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(INFERENCE_DIR / "input.jpg"),
        help="Path to the image you want to edit."
    )
    parser.add_argument(
        "--output",
        default=str(INFERENCE_DIR / "edited_output.png"),
        help="Path where the edited image will be saved."
    )
    parser.add_argument(
        "--prompt",
        default="turn the dog into a cinematic fantasy wolf",
        help="Edit instruction for the model."
    )
    parser.add_argument(
        "--negative-prompt",
        default="blurry, distorted, low quality",
        help="Things the model should avoid."
    )
    parser.add_argument("--strength", type=float, default=0.7)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--steps", type=int, default=30)
    return parser.parse_args()


def resolve_input_path(input_path):
    path = Path(input_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if path.exists():
        return path

    fallback_path = INFERENCE_DIR / "comparisons" / "input.jpg"
    if fallback_path.exists():
        print(f"Input image not found at: {path}")
        print(f"Using fallback input image: {fallback_path}")
        return fallback_path

    raise FileNotFoundError(
        f"Input image not found: {path}\n"
        f"Put your image at {INFERENCE_DIR / 'input.jpg'} or pass --input path\\to\\image.jpg"
    )


def main():
    args = parse_args()

    # ==========================================
    # DEVICE
    # ==========================================

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    # ==========================================
    # MODEL SETTINGS
    # ==========================================

    model_id = "runwayml/stable-diffusion-v1-5"

    lora_path = PROJECT_ROOT / "training" / "checkpoints" / "flickr8k_lora"

    # ==========================================
    # LOAD INPUT IMAGE
    # ==========================================

    input_image_path = resolve_input_path(args.input)

    image = Image.open(input_image_path).convert("RGB")

    image = image.resize((512, 512))

    print(f"Input image loaded: {input_image_path}")

    # ==========================================
    # LOAD IMG2IMG PIPELINE
    # ==========================================

    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )

    pipe = pipe.to(device)

    print("Base img2img pipeline loaded!")

    # ==========================================
    # LOAD LORA
    # ==========================================

    pipe.unet = PeftModel.from_pretrained(
        pipe.unet,
        lora_path
    )

    print("LoRA loaded!")

    # ==========================================
    # GENERATE EDITED IMAGE
    # ==========================================

    edited_image = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        image=image,
        strength=args.strength,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.steps
    ).images[0]

    # ==========================================
    # SAVE RESULT
    # ==========================================

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    edited_image.save(output_path)

    print(f"Edited image saved to: {output_path}")


if __name__ == "__main__":
    main()
