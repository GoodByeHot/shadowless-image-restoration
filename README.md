<div align="center">

# Shadowless Image Restoration

Mask-free single-image shadow removal with latent diffusion and detail injection

**影落无痕** · Chinese project name

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Web-Flask-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Paper](https://img.shields.io/badge/CVPR-2025-8A2BE2)](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_Detail-Preserving_Latent_Diffusion_for_Stable_Shadow_Removal_CVPR_2025_paper.html)
[![Code License](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)

</div>

![Shadowless Image Restoration Flask demo interface](assets/web-demo.jpg)

> The bundled demo interface is currently in Simplified Chinese; this repository's documentation is English-first.

## Overview

Shadowless Image Restoration is a curated public inference and demo release for removing shadows from a single RGB image without an input shadow mask. It wraps the official [StableShadowRemoval](https://github.com/Hiahia1369/StableShadowRemoval) inference path in:

- a portable batch-inference entry point;
- a local Flask interface for upload, before/after preview, logs, and download;
- environment-based path and runtime configuration; and
- selected input/output examples from the project archive.

The model follows a two-stage design. Stage I performs the primary shadow-removal step in Stable Diffusion's latent space. Stage II injects encoder-aligned detail into the VAE decoder, using DINOv2 features and RRDB-based Detail Injection Models (DIMs) to preserve fine structure.

> [!IMPORTANT]
> Model weights are not included. A complete run requires a Stable Diffusion 2 base model, a matched stage-one U-Net checkpoint, a matched stage-two VAE/DIM checkpoint, and DINOv2 weights. Model directories and common checkpoint extensions are excluded by `.gitignore`.

> [!NOTE]
> The project checkpoint used to generate the included examples is not present in the available source snapshot. Upstream public checkpoints can run the same class of pipeline, but pixel-identical reproduction of the examples is not expected.

## Example Results

The repository copies below contain no EXIF metadata. They are illustrative outputs rather than a benchmark claim.

<table>
  <tr>
    <th width="50%">Shadow input</th>
    <th width="50%">Restored output</th>
  </tr>
  <tr>
    <td><img src="assets/examples/input/room-shadow.jpg" alt="Indoor room with a strong cast shadow before restoration"></td>
    <td><img src="assets/examples/output/room-restored.jpg" alt="The same indoor room after shadow removal"></td>
  </tr>
  <tr>
    <td><img src="assets/examples/input/sofa-shadow.jpg" alt="Sofa scene with uneven illumination before restoration"></td>
    <td><img src="assets/examples/output/sofa-restored.jpg" alt="The same sofa scene after shadow removal"></td>
  </tr>
</table>

## Method

### Two-stage network

![Two-stage network in which latent diffusion removes shadows and VAE encoder plus DINOv2 features guide RRDB-based detail injection](assets/paper/paper-figure-2-network.png)

<sub>Paper Figure 2. Reproduced from Xu et al., *Detail-Preserving Latent Diffusion for Stable Shadow Removal*, [CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_Detail-Preserving_Latent_Diffusion_for_Stable_Shadow_Removal_CVPR_2025_paper.html) / [arXiv:2412.17630](https://arxiv.org/abs/2412.17630). The source figure was rasterized and tightly cropped; its labels and technical content were not redrawn. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).</sub>

The implementation used by this repository reflects three key ideas:

- **Mask-free conditioning:** the shadow image itself conditions the latent denoiser; no user-supplied shadow mask is required.
- **Latent-space removal:** a fine-tuned conditional U-Net performs iterative denoising to produce a shadow-free latent representation.
- **Detail injection:** VAE encoder and decoder features are fused inside RRDB-based DIM blocks. DINOv2 features condition selected blocks, and the learned residual updates the decoder features.

### Why the second stage matters

<table>
  <tr>
    <td width="50%"><img src="assets/paper/paper-figure-3-vae-latent-space.png" alt="Shadow and shadow-free images before and after VAE reconstruction, illustrating that latent encoding and decoding can lose fine text and texture"></td>
    <td width="50%"><img src="assets/paper/paper-figure-4-detail-injection.png" alt="Input, Stage I result, Stage II result, and RRDB feature visualization showing detail recovery after shadow removal"></td>
  </tr>
  <tr>
    <td valign="top"><strong>Paper Figure 3.</strong> VAE round trips can preserve the broad scene while losing fine text or texture.</td>
    <td valign="top"><strong>Paper Figure 4.</strong> Stage II restores high-frequency floor detail that is weakened after Stage I while retaining the shadow-removal result.</td>
  </tr>
</table>

<sub>Figures 3 and 4 are reproduced from the same paper and license as Figure 2. Each source figure was rasterized and tightly cropped; labels and technical content were not redrawn. Full provenance is recorded in [assets/paper/SOURCES.md](assets/paper/SOURCES.md).</sub>

## Requirements

The upstream baseline targets:

- Linux;
- Python 3.10;
- an NVIDIA GPU;
- CUDA 11.7, or another CUDA version compatible with the installed PyTorch build; and
- sufficient VRAM for the chosen input resolution.

The Flask page and health endpoint can be inspected without a GPU. Practical model inference is designed for CUDA; CPU inference is not the supported performance path.

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Autopoietic-AI/shadowless-image-restoration.git
cd shadowless-image-restoration
```

### 2. Create the environment

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the `torch` and `torchvision` builds that match your GPU and CUDA environment from the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the official StableShadowRemoval repository to commit `be3206a8`, which supplies the task-specific Diffusers modifications required by `inference.py`.

### 3. Prepare the models

The default `.env.example` expects this layout:

```text
models/
├── sd2_base/                         # Stable Diffusion 2 base model
├── stage_one_unet/
│   └── unet/                         # Stage-one conditional U-Net
└── stage_two_vae/
    └── checkpoint-26600/
        └── vae/                      # Stage-two VAE / DIM checkpoint
```

- Download the Stable Diffusion 2 base model from its [Hugging Face model page](https://huggingface.co/stabilityai/stable-diffusion-2) and follow its license and access terms.
- Obtain the stage-one and stage-two weights from StableShadowRemoval's [pretrained-model section](https://github.com/Hiahia1369/StableShadowRemoval#pretrained-models). Use checkpoints trained for the same dataset/configuration.
- Keep all weights outside Git. Common weight extensions and the `models/` directory are already ignored.

### 4. Configure the paths

```bash
cp .env.example .env
```

Set at least these paths:

```dotenv
SSR_MODEL_PATH=./models/sd2_base
SSR_UNET_PATH=./models/stage_one_unet/unet
SSR_VAE_PATH=./models/stage_two_vae/checkpoint-26600
```

DINOv2 source loading is pinned to commit `b8931f7b` for reproducibility. By default, `torch.hub` may access the network to retrieve the pinned repository and model weights. For a controlled deployment, review and use a local checkout:

```bash
git clone https://github.com/facebookresearch/dinov2.git vendor/dinov2
git -C vendor/dinov2 checkout b8931f7bf91576930313be2c6d6af376033b35f0
```

```dotenv
SSR_DINO_REPO=./vendor/dinov2
```

### 5. Run the Web demo

```bash
python app.py
```

Open <http://127.0.0.1:6006>. The health endpoint is:

```bash
curl http://127.0.0.1:6006/healthz
```

### 6. Run batch inference

With `.env.example`, input images are read from `assets/examples/input/` and outputs are written to `outputs/`:

```bash
python inference.py
```

Override the directories for a one-off run:

```bash
SSR_IMAGE_FOLDER=/path/to/input \
SSR_RESULT_DIR=/path/to/output \
python inference.py
```

Supported extensions are JPG, JPEG, PNG, WEBP, and BMP. Each output keeps the input filename.

## Configuration

Paths may be absolute or relative to the repository root.

| Variable | Default or example value | Purpose |
| --- | --- | --- |
| `SSR_MODEL_PATH` | `./models/sd2_base` | Stable Diffusion 2 directory or Hugging Face model ID |
| `SSR_UNET_PATH` | `./models/stage_one_unet/unet` | Stage-one U-Net checkpoint directory |
| `SSR_VAE_PATH` | `./models/stage_two_vae/checkpoint-26600` | Stage-two checkpoint containing `vae/` |
| `SSR_DINO_REPO` | pinned DINOv2 Git revision | `torch.hub` repository reference or reviewed local directory |
| `SSR_DEVICE` | `cuda:0` | PyTorch inference device |
| `SSR_IMAGE_FOLDER` | `./assets/examples/input` | Batch input directory; overridden per Web request |
| `SSR_RESULT_DIR` | `./outputs` | Batch output directory; overridden per Web request |
| `SSR_NUM_INFERENCE_STEPS` | `20` | Diffusion sampling steps |
| `SSR_SEED` | `1234` | Random seed |
| `SSR_PROMPT` | empty string | Optional text prompt passed to the pipeline |
| `SSR_HOST` | `127.0.0.1` | Flask bind address |
| `SSR_PORT` | `6006` | Flask port |
| `SSR_MAX_UPLOAD_MB` | `32` | Flask request-size limit in MiB |
| `SSR_INFER_TIMEOUT` | `1800` | Per-request subprocess timeout in seconds |
| `SSR_WEB_ROOT` | `./.runtime` | Web upload and output root |
| `SSR_INFER_SCRIPT` | `./inference.py` | Inference entry point launched by Flask |
| `CUDA_VISIBLE_DEVICES` | inherited; Web fallback `0` | GPU visibility for the inference subprocess |

## Engineering Views

The paper figures above are the canonical reference for the model. The following English-language diagrams provide a simplified implementation view and document the wrapper and runtime.

<details>
<summary><strong>Simplified two-stage implementation view</strong></summary>

![Simplified project view of Stage I latent denoising and Stage II RRDB-based detail injection](assets/diagrams/architecture.svg)

This diagram was redrawn and simplified from Paper Figure 2 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); its layout and labels were changed for this repository. Use the reproduced paper figure above as the canonical network specification.

</details>

<details>
<summary><strong>Web request workflow</strong></summary>

![Web request workflow from browser upload through Flask, subprocess inference, result discovery, and error responses](assets/diagrams/web-workflow.svg)

The request path applies an extension allowlist, a request-size cap, filename sanitization, per-request directory partitioning, and a subprocess timeout. These safeguards do **not** constitute MIME, magic-byte, or decoded-image validation.

</details>

<details>
<summary><strong>Runtime components and model boundaries</strong></summary>

![Runtime map showing the browser, Flask orchestration, inference process, GPU, storage directories, and external model checkpoints](assets/diagrams/runtime-components.svg)

Source code, transient files, and externally obtained model checkpoints remain separate. Checkpoints are loaded at runtime and are not distributed in this repository.

</details>

## Repository Layout

```text
.
├── app.py                         # Flask UI, routes, and subprocess orchestration
├── inference.py                   # Batch shadow-removal inference
├── requirements.txt               # Python dependencies and pinned upstream source
├── .env.example                   # Copyable runtime configuration
├── assets/
│   ├── diagrams/                  # Project engineering diagrams (SVG)
│   ├── paper/                     # CC BY 4.0 paper-figure crops and provenance
│   ├── examples/                  # Selected input/output pairs
│   └── web-demo.jpg               # Flask interface screenshot
├── THIRD_PARTY_NOTICES.md         # Upstream source and asset licensing
└── LICENSE                        # Apache License 2.0 for repository code
```

## Limitations and Security

- This release focuses on inference and a local demo. It does not include training data, full training logs, or project-trained checkpoints.
- Challenging backlighting, mixed-color illumination, and complex shadow boundaries may leave residual shadows or mild color shifts.
- The Flask app is a development demo without authentication, authorization, TLS, a task queue, rate limiting, or resource quotas. Do not expose it directly to the public Internet.
- Extension checks do not verify MIME type, file signatures, or decoded image contents. Add robust content validation before accepting untrusted uploads.
- Request IDs and per-request directories partition files for convenience; they are not access-control boundaries or process sandboxes. Subprocesses share the host account, GPU, and model paths.
- Uploaded and generated files remain under `SSR_WEB_ROOT`; there is no automatic retention or cleanup policy.
- The API returns the final 6,000 characters of the inference log to the requester. Logs may contain local paths or diagnostic details, so add redaction and access controls before deployment.
- The default remote DINOv2 path uses `torch.hub` with a pinned revision and executes upstream repository code. Prefer a reviewed local checkout in restricted environments.
- Only process images that you are authorized to use, especially when they contain people, documents, or other sensitive content.

## Acknowledgements and Citation

The inference backbone is adapted from the official [StableShadowRemoval](https://github.com/Hiahia1369/StableShadowRemoval) implementation of:

> Jiamin Xu, Yuxin Zheng, Zelong Li, Chi Wang, Renshu Gu, Weiwei Xu, and Gang Xu. *Detail-Preserving Latent Diffusion for Stable Shadow Removal*. CVPR 2025, pp. 7592-7602. [CVF paper](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_Detail-Preserving_Latent_Diffusion_for_Stable_Shadow_Removal_CVPR_2025_paper.html) · [arXiv:2412.17630](https://arxiv.org/abs/2412.17630)

```bibtex
@inproceedings{xu2025detail,
  title     = {Detail-Preserving Latent Diffusion for Stable Shadow Removal},
  author    = {Xu, Jiamin and Zheng, Yuxin and Li, Zelong and Wang, Chi and Gu, Renshu and Xu, Weiwei and Xu, Gang},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages     = {7592--7602},
  month     = {June},
  year      = {2025}
}
```

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for pinned revisions, upstream licenses, and paper-figure attribution.

## License

Repository code is licensed under the [Apache License 2.0](LICENSE). Paper-derived assets identified in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), including the crops in `assets/paper/` and the adapted architecture SVG, are separately licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and are not relicensed under Apache-2.0. Model weights, datasets, and other third-party dependencies remain subject to their original terms.
