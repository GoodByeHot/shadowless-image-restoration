<div align="center">

# 影落无痕 · Shadowless Image Restoration

基于潜空间扩散与细节注入的无掩膜图像去影推理与 Web 演示平台

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Web-Flask-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

</div>

![影落无痕 Web 演示界面](assets/web-demo.jpg)

## 项目简介

影落无痕面向复杂光照场景下的单幅图像阴影去除。项目采用“两阶段”思路：先利用条件 U-Net 在 Stable Diffusion 潜空间中削弱低频阴影，再由融合 DINOv2 语义特征的 VAE 细节注入模块恢复纹理与边缘，最终输出光照更均匀的图像。

本仓库是项目结项代码的安全公开版，包含：

- 可移植的批量推理脚本；
- 支持上传、处理、前后对比、日志查看与结果下载的 Flask 页面；
- 环境变量配置示例、依赖清单和模型目录约定；
- 经隐私筛查的真实输入/输出样例。

> [!IMPORTANT]
> GitHub 不适合直接存放本项目数 GB 的模型权重。本仓库不包含 Stable Diffusion 2、项目微调 U-Net、VAE/DIM 或 DINOv2 权重；完整推理需按下文单独下载。训练流程与底层 Diffusers 修改来自官方 [StableShadowRemoval](https://github.com/Hiahia1369/StableShadowRemoval) 实现。

> [!NOTE]
> 生成公开示例时使用的项目检查点没有包含在现有代码快照中，因此本仓库尚未完成缺失权重条件下的端到端复现。使用上游公开检查点可以运行同类流程，但输出不保证与示例逐像素一致。

## 效果展示

下列图片来自项目现有推理结果。公开版仅保留不含人脸、证件和定位信息的样例。

<table>
  <tr>
    <th width="50%">原图 · 阴影输入</th>
    <th width="50%">去影结果</th>
  </tr>
  <tr>
    <td><img src="assets/examples/input/room-shadow.jpg" alt="室内场景原图"></td>
    <td><img src="assets/examples/output/room-restored.jpg" alt="室内场景去影结果"></td>
  </tr>
  <tr>
    <td><img src="assets/examples/input/sofa-shadow.jpg" alt="沙发场景原图"></td>
    <td><img src="assets/examples/output/sofa-restored.jpg" alt="沙发场景去影结果"></td>
  </tr>
</table>

## 技术路线

```mermaid
flowchart LR
    A[含阴影图像] --> B[尺寸补齐与归一化]
    B --> C[条件 U-Net]
    C --> D[潜空间低频阴影去除]
    B --> E[DINOv2 语义特征]
    D --> F[VAE 解码与细节注入]
    E --> F
    F --> G[裁剪至原始尺寸]
    G --> H[无阴影结果]
```

核心设计：

- **无掩膜输入**：直接学习含阴影图像到无阴影图像的映射，无需用户提供阴影 Mask。
- **潜空间扩散**：复用 Stable Diffusion 的生成先验，以条件 U-Net 完成主要光影校正。
- **细节注入**：在 VAE 解码阶段补偿扩散与压缩过程可能损失的高频纹理。
- **语义引导**：利用 DINOv2 高层特征辅助区分真实纹理和阴影边界。
- **工程封装**：网页端按请求隔离上传与输出目录，并通过独立推理进程调用 GPU。

## 环境要求

建议使用与上游实现一致的环境：

- Linux；
- Python 3.10；
- NVIDIA GPU；
- CUDA 11.7 或与所安装 PyTorch 匹配的 CUDA 版本；
- 可用显存取决于输入分辨率，首次测试建议使用中等分辨率图片。

CPU 模式可用于页面和接口检查，但当前模型推理主要面向 CUDA GPU。

## 快速开始

### 1. 克隆仓库

```bash
git clone https://github.com/GoodByeHot/shadowless-image-restoration.git
cd shadowless-image-restoration
```

### 2. 创建环境并安装依赖

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

请先根据显卡与 CUDA 版本，从 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 安装匹配的 `torch` 和 `torchvision`，随后执行：

```bash
pip install -r requirements.txt
```

`requirements.txt` 将官方 StableShadowRemoval 固定到提交 `be3206a8`，以获得该任务所需的 Diffusers 扩展。

### 3. 准备模型

推荐目录结构如下：

```text
models/
├── sd2_base/                         # Stable Diffusion 2 基础模型
├── stage_one_unet/
│   └── unet/                         # 第一阶段条件 U-Net
└── stage_two_vae/
    └── checkpoint-26600/
        └── vae/                      # 第二阶段 VAE / 细节注入权重
```

- Stable Diffusion 2 基础模型可从 [Hugging Face](https://huggingface.co/stabilityai/stable-diffusion-2) 获取，并遵守其模型许可与访问要求。
- 第一、二阶段预训练权重见 StableShadowRemoval 的 [Pretrained models](https://github.com/Hiahia1369/StableShadowRemoval#pretrained-models)。请选择相互匹配的数据集检查点。
- 模型目录与 `*.safetensors`、`*.ckpt`、`*.pt` 等权重已被 `.gitignore` 排除，不会被误提交。

### 4. 配置路径

```bash
cp .env.example .env
```

根据实际位置修改 `.env` 中的三个关键配置：

```dotenv
SSR_MODEL_PATH=./models/sd2_base
SSR_UNET_PATH=./models/stage_one_unet/unet
SSR_VAE_PATH=./models/stage_two_vae/checkpoint-26600
```

DINOv2 默认固定到与 PyTorch 2.0 / CUDA 11.7 基线兼容的提交 `b8931f7b`。如需避免运行时从网络加载代码，可先将已审查的 DINOv2 仓库检出到本地，再设置：

```bash
git clone https://github.com/facebookresearch/dinov2.git vendor/dinov2
git -C vendor/dinov2 checkout b8931f7bf91576930313be2c6d6af376033b35f0
```

```dotenv
SSR_DINO_REPO=./vendor/dinov2
```

### 5. 启动 Web 演示

```bash
python app.py
```

浏览器访问 <http://127.0.0.1:6006>，上传图片后即可执行推理并下载结果。健康检查接口为：

```bash
curl http://127.0.0.1:6006/healthz
```

### 6. 命令行批量推理

`.env.example` 默认把 `assets/examples/input/` 作为输入，将结果写入 `outputs/`：

```bash
python inference.py
```

也可临时指定其他目录：

```bash
SSR_IMAGE_FOLDER=/path/to/input \
SSR_RESULT_DIR=/path/to/output \
python inference.py
```

支持 JPG、JPEG、PNG、WEBP 和 BMP。输出文件沿用输入文件名。

## 配置项

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `SSR_MODEL_PATH` | `./models/sd2_base` | Stable Diffusion 2 模型目录或 Hugging Face 模型 ID |
| `SSR_UNET_PATH` | `./models/stage_one_unet/unet` | 第一阶段 U-Net 检查点 |
| `SSR_VAE_PATH` | `./models/stage_two_vae/checkpoint-26600` | 包含 `vae/` 的第二阶段检查点 |
| `SSR_DINO_REPO` | 固定的 DINOv2 Git 提交 | `torch.hub` 仓库引用或本地目录 |
| `SSR_DEVICE` | `cuda:0` | 推理设备 |
| `SSR_NUM_INFERENCE_STEPS` | `20` | 扩散采样步数 |
| `SSR_SEED` | `1234` | 随机种子 |
| `SSR_HOST` | `127.0.0.1` | Web 监听地址 |
| `SSR_PORT` | `6006` | Web 端口 |
| `SSR_INFER_TIMEOUT` | `1800` | 单次 Web 推理超时秒数 |

## 项目结构

```text
.
├── app.py                    # Flask 页面、上传与推理进程封装
├── inference.py              # 批量去影推理
├── requirements.txt          # Python 依赖与固定上游提交
├── .env.example              # 可复制的运行配置
├── assets/
│   ├── web-demo.jpg          # 页面截图
│   └── examples/             # 经隐私筛查的真实前后对比图
├── THIRD_PARTY_NOTICES.md    # 上游来源与第三方许可说明
└── LICENSE                   # Apache License 2.0
```

## 已知限制与安全说明

- 当前公开版聚焦推理和网页演示，不包含项目训练数据、完整训练日志或自训练权重。
- 极端背光、多色光源和复杂阴影边界仍可能出现残留或轻微色偏。
- Web 服务用于本地演示，未实现账号鉴权、任务队列或速率限制；不要直接暴露到公网。
- 推理日志会返回浏览器用于调试，部署前应增加日志脱敏与访问控制。
- 上传他人照片、证件或其他敏感图片前，请确认已获得授权。

## 致谢与引用

本项目的推理主干基于 [StableShadowRemoval](https://github.com/Hiahia1369/StableShadowRemoval)，其论文为：

> Jiamin Xu et al. *Detail-Preserving Latent Diffusion for Stable Shadow Removal*. CVPR 2025. [arXiv:2412.17630](https://arxiv.org/abs/2412.17630)

```bibtex
@inproceedings{xu2025detail,
  title     = {Detail-Preserving Latent Diffusion for Stable Shadow Removal},
  author    = {Xu, Jiamin and Zheng, Yuxin and Li, Zelong and Wang, Chi and Gu, Renshu and Xu, Weiwei and Xu, Gang},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2025}
}
```

具体来源、固定提交与许可关系见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 许可证

本仓库代码采用 [Apache License 2.0](LICENSE)。模型权重、数据集和第三方依赖仍分别受其原始许可约束。
