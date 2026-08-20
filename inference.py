"""Batch inference for the Shadowless image-restoration demo.

The inference flow is adapted from Hiahia1369/StableShadowRemoval, licensed
under Apache-2.0. See THIRD_PARTY_NOTICES.md for attribution.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.utils as transformers_utils
from PIL import Image
from tqdm.auto import tqdm
from torchvision.transforms.functional import pil_to_tensor
from dotenv import load_dotenv

# Compatibility with transformer releases that no longer expose this symbol.
if not hasattr(transformers_utils, "FLAX_WEIGHTS_NAME"):
    transformers_utils.FLAX_WEIGHTS_NAME = "flax_model.msgpack"

from diffusers import (  # noqa: E402
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


def env_path(name: str, default: str) -> Path:
    """Return an environment-configured path relative to this repository."""
    value = Path(os.environ.get(name, default)).expanduser()
    if not value.is_absolute():
        value = PROJECT_ROOT / value
    return value.resolve()


def model_reference(name: str, default: str) -> str:
    """Resolve an explicit local path while preserving a Hugging Face model ID."""
    value = os.environ.get(name, default)
    path = Path(value).expanduser()
    candidate = path if path.is_absolute() else PROJECT_ROOT / path
    if path.is_absolute() or value.startswith((".", "~")) or candidate.exists():
        return str(candidate.resolve())
    return value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def image_transform(image: Image.Image) -> tuple[torch.Tensor, int, int, int, int]:
    tensor = pil_to_tensor(image)
    height, width = tensor.shape[-2:]
    if height < 2 or width < 2:
        raise ValueError("Input images must be at least 2 x 2 pixels.")

    pad_height = (-height) % 16
    pad_width = (-width) % 16
    tensor = F.pad(tensor, (0, pad_width, 0, pad_height), "reflect")
    tensor = tensor / 255.0 * 2.0 - 1.0
    return tensor.unsqueeze(0), height, width, height + pad_height, width + pad_width


def load_dino(device: str, dtype: torch.dtype):
    repo = os.environ.get(
        "SSR_DINO_REPO",
        "facebookresearch/dinov2:b8931f7bf91576930313be2c6d6af376033b35f0",
    )
    repo_path = Path(repo).expanduser()
    if repo_path.exists():
        model = torch.hub.load(str(repo_path.resolve()), "dinov2_vitl14", source="local")
    else:
        model = torch.hub.load(
            repo,
            "dinov2_vitl14",
            trust_repo=True,
            skip_validation=True,
        )
    return model.to(device=device, dtype=dtype).eval()


def main() -> None:
    model_path = model_reference("SSR_MODEL_PATH", "stabilityai/stable-diffusion-2")
    unet_path = str(env_path("SSR_UNET_PATH", "models/stage_one_unet/unet"))
    vae_path = str(env_path("SSR_VAE_PATH", "models/stage_two_vae/checkpoint-26600"))
    image_dir = env_path("SSR_IMAGE_FOLDER", "assets/examples/input")
    result_dir = env_path("SSR_RESULT_DIR", "outputs")
    device = os.environ.get("SSR_DEVICE", "cuda:0")
    seed = int(os.environ.get("SSR_SEED", "1234"))
    num_steps = int(os.environ.get("SSR_NUM_INFERENCE_STEPS", "20"))
    prompt = os.environ.get("SSR_PROMPT", "")

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA-capable GPU is available.")
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {image_dir}")
    if not Path(unet_path).is_dir():
        raise FileNotFoundError(f"Stage-one U-Net checkpoint does not exist: {unet_path}")
    if not Path(vae_path).is_dir():
        raise FileNotFoundError(f"Stage-two VAE checkpoint does not exist: {vae_path}")

    result_dir.mkdir(parents=True, exist_ok=True)
    image_files = sorted(
        path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_files:
        raise FileNotFoundError(f"No supported images found in: {image_dir}")

    set_seed(seed)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32

    unet = UNet2DConditionModel.from_pretrained(unet_path, torch_dtype=dtype)
    vae = AutoencoderKL.from_pretrained(vae_path, torch_dtype=dtype, subfolder="vae")
    add_cfw = bool(getattr(vae.config, "add_cfw", False))
    add_dino = bool(getattr(vae.config, "add_dino", True))
    dino_net = load_dino(device, dtype) if add_dino else None

    scheduler = DDPMScheduler.from_pretrained(model_path, subfolder="scheduler")
    scheduler.register_to_config(prediction_type="sample")
    pipeline = StableDiffusionPipeline.from_pretrained(
        model_path,
        unet=unet,
        vae=vae,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
        torch_dtype=dtype,
    ).to(device)

    with torch.inference_mode():
        for input_path in tqdm(image_files, desc="Removing shadows"):
            condition = Image.open(input_path).convert("RGB")
            condition, height, width, padded_height, padded_width = image_transform(condition)
            dino = None

            if dino_net is not None:
                patch_size = 14
                resize = nn.UpsamplingBilinear2d(
                    size=(
                        int(padded_height * patch_size / 16),
                        int(padded_width * patch_size / 16),
                    )
                )
                dino_input = resize(condition).to(device=device, dtype=dtype)
                dino = dino_net.get_intermediate_layers(dino_input, 4, True)[3]

            output = pipeline(
                condition,
                prompt,
                dino=dino,
                add_cfw=add_cfw,
                num_inference_steps=num_steps,
                output_type="pil",
            ).images[0]
            output.crop((0, 0, width, height)).save(result_dir / input_path.name)


if __name__ == "__main__":
    main()
