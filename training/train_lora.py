import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, StableDiffusionPipeline
from peft import LoraConfig, get_peft_model
from tqdm.auto import tqdm

from training.dataset import create_dataloader, load_flickr8k


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--mid-checkpoint-percent", type=float, default=50.0)
    parser.add_argument("--validation-every", type=int, default=50)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="training/outputs/lora_validation")
    parser.add_argument("--checkpoint-dir", type=str, default="training/checkpoints")
    return parser.parse_args()


def get_validation_prompts():
    return [
        "a dog running through a grassy field",
        "a child playing near a lake",
        "a group of people standing outside",
    ]


def save_lora_checkpoint(unet, checkpoint_root, step):
    checkpoint_path = checkpoint_root / f"checkpoint_step_{step}"
    unet.save_pretrained(checkpoint_path)
    print(f"Saved checkpoint: {checkpoint_path}", flush=True)


def get_mid_checkpoint_step(total_steps, percent):
    if total_steps <= 1 or percent <= 0:
        return None

    percent = min(percent, 100.0)
    return max(1, round(total_steps * (percent / 100.0)))


def generate_validation_images(
    pipe,
    prompts,
    output_dir,
    step,
    num_inference_steps,
    guidance_scale,
    seed,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    was_training = pipe.unet.training
    pipe.unet.eval()

    generator_device = pipe.device.type if pipe.device.type != "mps" else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(seed + step)

    with torch.no_grad():
        for index, prompt in enumerate(prompts, start=1):
            image = pipe(
                prompt=prompt,
                negative_prompt="blurry, distorted, low quality",
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]

            image_path = output_dir / f"step_{step:06d}_sample_{index}.png"
            image.save(image_path)

    if was_training:
        pipe.unet.train()

    print(f"Saved validation images for step {step}: {output_dir}", flush=True)


def train_one_batch(batch, vae, text_encoder, unet, noise_scheduler, optimizer, device, dtype):
    pixel_values = batch["pixel_values"].to(device=device, dtype=dtype)
    input_ids = batch["input_ids"].to(device)

    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample()
        latents = latents * 0.18215
        encoder_hidden_states = text_encoder(input_ids)[0]

    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0,
        noise_scheduler.config.num_train_timesteps,
        (latents.shape[0],),
        device=device,
    ).long()

    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
    noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
    loss = F.mse_loss(noise_pred, noise)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()


def main():
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model_id = "runwayml/stable-diffusion-v1-5"
    checkpoint_root = Path(args.checkpoint_dir)
    validation_output_dir = Path(args.output_dir)
    final_checkpoint_path = checkpoint_root / "flickr8k_lora"

    checkpoint_root.mkdir(parents=True, exist_ok=True)
    validation_output_dir.mkdir(parents=True, exist_ok=True)

    print("Device:", device, flush=True)

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
    )
    pipe = pipe.to(device)

    vae = pipe.vae
    unet = pipe.unet
    text_encoder = pipe.text_encoder

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=4,
        lora_alpha=16,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        lora_dropout=0.1,
        bias="none",
    )

    unet = get_peft_model(unet, lora_config)
    pipe.unet = unet
    unet.print_trainable_parameters()

    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    train_dataset, _, _ = load_flickr8k()
    train_loader = create_dataloader(train_dataset, batch_size=args.batch_size)
    planned_steps = args.epochs * len(train_loader)
    total_train_steps = (
        min(planned_steps, args.max_train_steps)
        if args.max_train_steps is not None
        else planned_steps
    )
    mid_checkpoint_step = get_mid_checkpoint_step(
        total_train_steps,
        args.mid_checkpoint_percent,
    )
    saved_mid_checkpoint = False

    print("Dataset size:", len(train_dataset), flush=True)
    print("Epochs:", args.epochs, flush=True)
    print("Planned training steps:", total_train_steps, flush=True)
    if args.save_every > 0:
        print("Save every:", args.save_every, "steps", flush=True)
    if mid_checkpoint_step is not None:
        print(
            f"Mid checkpoint: step {mid_checkpoint_step} "
            f"({args.mid_checkpoint_percent:g}% of planned training)",
            flush=True,
        )
    print("Validate every:", args.validation_every, "steps", flush=True)

    optimizer = torch.optim.AdamW(
        (param for param in unet.parameters() if param.requires_grad),
        lr=args.learning_rate,
    )

    validation_prompts = get_validation_prompts()
    epoch_losses = []
    global_step = 0

    unet.train()

    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        epoch_step_count = 0
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.epochs}",
            leave=True,
        )

        for batch in progress_bar:
            if args.max_train_steps is not None and global_step >= args.max_train_steps:
                break

            global_step += 1
            epoch_step_count += 1

            loss_value = train_one_batch(
                batch=batch,
                vae=vae,
                text_encoder=text_encoder,
                unet=unet,
                noise_scheduler=noise_scheduler,
                optimizer=optimizer,
                device=device,
                dtype=dtype,
            )

            running_loss += loss_value
            average_loss = running_loss / epoch_step_count
            progress_bar.set_postfix(
                step=global_step,
                loss=f"{loss_value:.4f}",
                avg=f"{average_loss:.4f}",
            )

            if args.save_every > 0 and global_step % args.save_every == 0:
                save_lora_checkpoint(unet, checkpoint_root, global_step)

            if (
                mid_checkpoint_step is not None
                and not saved_mid_checkpoint
                and global_step >= mid_checkpoint_step
            ):
                save_lora_checkpoint(unet, checkpoint_root, global_step)
                saved_mid_checkpoint = True

            if args.validation_every > 0 and global_step % args.validation_every == 0:
                generate_validation_images(
                    pipe=pipe,
                    prompts=validation_prompts,
                    output_dir=validation_output_dir,
                    step=global_step,
                    num_inference_steps=args.num_inference_steps,
                    guidance_scale=args.guidance_scale,
                    seed=args.seed,
                )

        if epoch_step_count > 0:
            epoch_average_loss = running_loss / epoch_step_count
            epoch_losses.append(
                {
                    "epoch": epoch,
                    "steps": epoch_step_count,
                    "average_loss": epoch_average_loss,
                }
            )
            print(
                f"Epoch {epoch} average loss: {epoch_average_loss:.4f}",
                flush=True,
            )

        if args.max_train_steps is not None and global_step >= args.max_train_steps:
            break

    unet.save_pretrained(final_checkpoint_path)
    print(f"Final LoRA checkpoint saved: {final_checkpoint_path}", flush=True)

    metrics_path = validation_output_dir / "loss_history.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(epoch_losses, file, indent=2)

    generate_validation_images(
        pipe=pipe,
        prompts=validation_prompts,
        output_dir=validation_output_dir,
        step=global_step,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
    )

    print(f"Loss history saved: {metrics_path}", flush=True)
    print("Training complete.", flush=True)


if __name__ == "__main__":
    main()
