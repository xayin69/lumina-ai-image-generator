import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline, DDPMScheduler

from training.dataset import load_flickr8k, create_dataloader


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full-unet",
        action="store_true",
        help="Train the whole UNet. Slow on CPU; useful for real fine-tuning checks."
    )
    return parser.parse_args()


def configure_trainable_unet_params(unet, full_unet=False):
    if full_unet:
        unet.requires_grad_(True)
        return unet.parameters()

    unet.requires_grad_(False)
    unet.conv_out.requires_grad_(True)
    return unet.conv_out.parameters()


# ==========================================
# ONE TRAINING STEP TEST
# ==========================================

def train_one_step(train_loader, vae, text_encoder, unet, noise_scheduler, optimizer, device):
    batch = next(iter(train_loader))

    model_dtype = next(vae.parameters()).dtype
    pixel_values = batch["pixel_values"].to(device=device, dtype=model_dtype)
    input_ids = batch["input_ids"].to(device)

    # 1. Encode image → latent space
    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample()
        latents = latents * 0.18215

    # 2. Encode text
    with torch.no_grad():
        encoder_hidden_states = text_encoder(input_ids)[0]

    # 3. Add noise
    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0,
        noise_scheduler.config.num_train_timesteps,
        (latents.shape[0],),
        device=device
    ).long()

    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

    # 4. UNet prediction
    noise_pred = unet(
        noisy_latents,
        timesteps,
        encoder_hidden_states
    ).sample

    # 5. Loss
    loss = F.mse_loss(noise_pred, noise)

    # 6. Backprop
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    print("Loss:", loss.item())


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    args = parse_args()

    # ==========================================
    # SETUP
    # ==========================================

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    model_id = "runwayml/stable-diffusion-v1-5"

    # ==========================================
    # LOAD PIPELINE COMPONENTS
    # ==========================================

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32
    )

    pipe = pipe.to(device)

    # Extract components
    vae = pipe.vae
    unet = pipe.unet
    text_encoder = pipe.text_encoder

    # Freeze VAE + text encoder (we only train UNet later)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    trainable_params = configure_trainable_unet_params(
        unet,
        full_unet=args.full_unet
    )

    unet.train()

    # Noise scheduler (IMPORTANT for diffusion training)
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    # ==========================================
    # LOAD DATA
    # ==========================================

    train_dataset, val_dataset, test_dataset = load_flickr8k()
    train_loader = create_dataloader(train_dataset, batch_size=1)

    print("Dataset loaded:", len(train_dataset))

    # ==========================================
    # OPTIMIZER (ONLY UNet)
    # ==========================================

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=1e-5
    )
    
    print("Starting 1-step training test...")
    train_one_step(
        train_loader,
        vae,
        text_encoder,
        unet,
        noise_scheduler,
        optimizer,
        device
    )
    print("Test training step completed successfully.")
  
