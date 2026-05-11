import torch
from pathlib import Path

try:
    from multiprocess import resource_tracker
except ImportError:
    resource_tracker = None

if resource_tracker is not None:
    original_stop_locked = resource_tracker.ResourceTracker._stop_locked

    def _stop_locked_compatible(self, *args, **kwargs):
        recursion_count = getattr(self._lock, "_recursion_count", None)
        if recursion_count is None:
            return
        return original_stop_locked(self, *args, **kwargs)

    resource_tracker.ResourceTracker._stop_locked = _stop_locked_compatible

from datasets import Dataset, load_dataset, concatenate_datasets
from torchvision import transforms
from torch.utils.data import DataLoader, default_collate
from PIL import Image
from transformers import CLIPTokenizer


# ==========================================
# TOKENIZER
# ==========================================
tokenizer = CLIPTokenizer.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    subfolder="tokenizer"
)

# ==========================================
# IMAGE TRANSFORMS
# ==========================================

image_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# ==========================================
# LOAD DATASET
# ==========================================

def load_cached_flickr8k():
    cache_root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "datasets"
        / "jxie___flickr8k"
        / "default"
        / "0.0.0"
    )

    if not cache_root.exists():
        return None

    cache_dirs = [
        path for path in cache_root.iterdir()
        if path.is_dir() and (path / "dataset_info.json").exists()
    ]

    if not cache_dirs:
        return None

    cache_dir = max(cache_dirs, key=lambda path: path.stat().st_mtime)
    train_files = sorted(cache_dir.glob("flickr8k-train-*.arrow"))
    val_file = cache_dir / "flickr8k-validation.arrow"
    test_file = cache_dir / "flickr8k-test.arrow"

    if not train_files or not val_file.exists() or not test_file.exists():
        return None

    train_dataset = concatenate_datasets([
        Dataset.from_file(str(path))
        for path in train_files
    ])
    val_dataset = Dataset.from_file(str(val_file))
    test_dataset = Dataset.from_file(str(test_file))

    return train_dataset, val_dataset, test_dataset


def load_flickr8k():
    cached_dataset = load_cached_flickr8k()
    if cached_dataset is not None:
        print("Loaded Flickr8k from local Hugging Face cache", flush=True)
        return cached_dataset

    ds_train = load_dataset("jxie/flickr8k", split="train")
    ds_val = load_dataset("jxie/flickr8k", split="validation")
    ds_test = load_dataset("jxie/flickr8k", split="test")

    full_dataset = concatenate_datasets([
        ds_train,
        ds_val,
        ds_test
    ])

    split_80_20 = full_dataset.train_test_split(
        test_size=0.2,
        seed=42
    )

    train_dataset = split_80_20["train"]
    temp_dataset = split_80_20["test"]

    split_10_10 = temp_dataset.train_test_split(
        test_size=0.5,
        seed=42
    )

    val_dataset = split_10_10["train"]
    test_dataset = split_10_10["test"]

    return train_dataset, val_dataset, test_dataset

# ==========================================
# PROCESS EXAMPLES
# ==========================================

def transform_examples(example):

    images = [
        image_transform(image.convert("RGB"))
        for image in example["image"]
    ]

    captions = example["caption_0"]

    tokens = tokenizer(
        captions,
        padding="max_length",
        truncation=True,
        max_length=77,
        return_tensors="pt"
    )

    return {
        "pixel_values": images,
        "input_ids": tokens.input_ids,
        "attention_mask": tokens.attention_mask,
        "caption": captions
    }

# ==========================================
# CREATE DATALOADER
# ==========================================

def create_dataloader(dataset, batch_size=4):

    transformed_dataset = dataset.with_transform(transform_examples)

    dataloader = DataLoader(
        transformed_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=default_collate
    )

    return dataloader
