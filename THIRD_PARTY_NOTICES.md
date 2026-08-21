# Third-Party Notices

This file records the principal upstream code, model, and media dependencies referenced by this repository. Third-party components remain under their original licenses and terms.

## StableShadowRemoval

The inference flow is adapted from the official [Hiahia1369/StableShadowRemoval](https://github.com/Hiahia1369/StableShadowRemoval) implementation at commit [`be3206a88dae96dbd99f7cd6f7836d1954950802`](https://github.com/Hiahia1369/StableShadowRemoval/commit/be3206a88dae96dbd99f7cd6f7836d1954950802).

StableShadowRemoval is distributed under the [Apache License 2.0](https://github.com/Hiahia1369/StableShadowRemoval/blob/main/LICENSE) and contains the task-specific Diffusers changes used by `inference.py`.

## Hugging Face Diffusers

StableShadowRemoval is based on [Hugging Face Diffusers](https://github.com/huggingface/diffusers), which is distributed under the [Apache License 2.0](https://github.com/huggingface/diffusers/blob/main/LICENSE).

## DINOv2

DINOv2 source loading defaults to [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) at commit [`b8931f7bf91576930313be2c6d6af376033b35f0`](https://github.com/facebookresearch/dinov2/commit/b8931f7bf91576930313be2c6d6af376033b35f0). The source code and downloaded pretrained weights remain subject to the licenses and terms published by the upstream project.

## Paper-Derived Figures

The following assets are reproduced from Figures 2, 3, and 4 of:

> Jiamin Xu, Yuxin Zheng, Zelong Li, Chi Wang, Renshu Gu, Weiwei Xu, and Gang Xu. *Detail-Preserving Latent Diffusion for Stable Shadow Removal*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2025, pp. 7592-7602. [CVF publication page](https://openaccess.thecvf.com/content/CVPR2025/html/Xu_Detail-Preserving_Latent_Diffusion_for_Stable_Shadow_Removal_CVPR_2025_paper.html) · [arXiv:2412.17630](https://arxiv.org/abs/2412.17630)

- `assets/paper/paper-figure-2-network.png`
- `assets/paper/paper-figure-3-vae-latent-space.png`
- `assets/paper/paper-figure-4-detail-injection.png`

The figures were rasterized from the arXiv v1 PDF and tightly cropped. No labels or technical content were translated, redrawn, or semantically altered. The arXiv record identifies the paper as licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Reuse requires appropriate credit, a link to the license, and an indication of changes. See [`assets/paper/SOURCES.md`](assets/paper/SOURCES.md) for the per-file provenance record.

`assets/diagrams/architecture.svg` is an adapted work based on Paper Figure 2. It was redrawn with a new layout and English explanatory labels, and it intentionally simplifies the canonical network for repository documentation. It is distributed under the same [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms; the reproduced Paper Figure 2 remains the authoritative architecture reference.

These paper-derived assets are not relicensed under this repository's Apache-2.0 license, and their inclusion does not imply endorsement by the paper authors.

## Model Weights and Datasets

No third-party model weights or datasets are redistributed in this repository. Stable Diffusion 2, StableShadowRemoval checkpoints, DINOv2 weights, and any datasets obtained by users remain subject to their respective model cards, licenses, access conditions, and dataset terms.
