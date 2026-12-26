# STEP

![Python 3.13.9](https://img.shields.io/badge/Python-3.13.9-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch 2.11.0](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?style=flat-square&logo=nvidia&logoColor=white)
![PASCAL VOC 2012 validation mIoU 88.21%](https://img.shields.io/badge/VOC%202012%20val-88.21%25%20mIoU-266784?style=flat-square)

**STEP（STrataEdge-Pspnet）** 在 DINOv3 ViT-S/16 + PSPNet 上细化语义分割边界。多层语义特征引导浅层 RGB 分支提取细节，同一张边界概率图控制采样位移和类别残差。

![VOC 分割样例。从左到右为输入、标注、DINOv3 + PSPNet、STEP-C 和 STEP-ZC。灰色标注不计分。](docs/figures/comparison.png)

## 实验结果

PASCAL VOC 2012 验证集，1,449 张图，640 × 640 全图单尺度推理。三组均微调末 4 个 Transformer 块、最终 LayerNorm 和分割头，按验证集整体 mIoU 选轮，训练种子为 42。

| 模型与权重 | 整体 mIoU | 8 像素边界带 mIoU |
|:---|---:|---:|
| [DINOv3 + PSPNet](https://huggingface.co/HF0722/STEP/resolve/main/DINOv3-PSPNet.pt?download=true) | 87.58% | 62.80% |
| [STEP-C](https://huggingface.co/HF0722/STEP/resolve/main/STEP-C.pt?download=true) | 88.16% | **70.35%** |
| [STEP-ZC](https://huggingface.co/HF0722/STEP/resolve/main/STEP-ZC.pt?download=true) | **88.21%** | 70.29% |

**STEP-C** 为每个图像块内的 4 × 4 个查询点编码相对坐标。**STEP-ZC** 将坐标输入置零，保留通道调制和可学习位移。两版的边界带 mIoU 分别比基线提高 **7.55 和 7.49 个百分点**。

边界带仅占有效像素的 1.27%，却占 STEP-C 全图错分像素净减少量的 71.08%。相比基线，STEP-C 多约 16.4 万个可训练参数，在 RTX 4060 Laptop GPU 上单图前向耗时增加 1.25 ms。[评测协议与开销](docs/protocol.md)

### 泛化

直接使用 VOC 权重，两版在三套外部标注上的 **8 像素边界带 mIoU** 均高于基线。

| 评测数据 | 图像数 | 基线 | STEP-C | STEP-ZC |
|:---|---:|---:|---:|---:|
| COCO 2017 val | 5,000 | 49.61% | 52.16% | 52.14% |
| COCO-ReM val | 5,000 | 54.22% | 58.06% | 58.15% |
| KITTI Semantic | 200 | 41.87% | 47.47% | 47.25% |

COCO 与 COCO-ReM 共用图像和预测。KITTI 的有标注训练图仅用于评测。各数据集按[项目类别映射](docs/study-design.md)计分，分数不用于官方排名。

<details>
<summary>VOC 门控消融与固定权重干预</summary>

- **共享门控**在带内取得 70.35% mIoU。保留边界监督，分别重训无门控和独立双门对照后，结果为 70.52% 和 70.38%。单次训练未显示共享门控的稳定优势。
- 将 STEP-C 的**坐标调制参数**替换为空间均值，带内 mIoU 下降 0.17 个百分点。完全跳过调制则下降 13.82 个百分点。
- 仅模糊 STEP-C 的**浅层 RGB 输入**，带内 mIoU 下降 0.82 个百分点。打乱图块后下降 9.24 个百分点，但也引入了接缝。

</details>

[完整实验报告与配对区间](docs/study.md) · [逐图统计](results/study) · [补充实验复现](docs/reproduce-study.md)

## 复现

在仓库根目录用 NumPy 离线复核分割指标和配对区间，无需下载权重或数据集。

```powershell
python -m tools.compare --bootstrap
python -m tools.study.report
```

<details>
<summary>安装、单图推理与 VOC 训练</summary>

使用 Python 3.13、Git 和支持 CUDA 12.8 的 NVIDIA 显卡，在 PowerShell 中执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m tools.setup_backbone
```

从 [DINOv3](https://github.com/facebookresearch/dinov3#pretrained-models) 获取 `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` 并放入仓库根目录。[Hugging Face](https://huggingface.co/HF0722/STEP/tree/main) 仅提供三条主线的最佳检查点，包含微调后的末 4 个块、最终 LayerNorm 和分割头。

将 `image.jpg` 换成待分割图片，输出类别索引图和叠加图。

```powershell
New-Item -ItemType Directory -Force weights
Invoke-WebRequest https://huggingface.co/HF0722/STEP/resolve/main/STEP-ZC.pt -OutFile weights/STEP-ZC.pt
python predict.py image.jpg mask.png --checkpoint weights/STEP-ZC.pt --overlay overlay.png
```

将 [VOC 2012 train/val](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/#data) 解压至 `data/VOCdevkit/VOC2012/`。两条命令分别用于评测已下载的权重和重新微调 STEP-ZC，可独立运行。

```powershell
python evaluate.py weights/STEP-ZC.pt
python train.py no_coord4 --evaluate
```

</details>

## 参考与许可

沿用 [DINOv3 + PSPNet](https://github.com/slowroedeer/dinov3-pspnet) 的解码器，设计参考 [ViT-Up](https://arxiv.org/abs/2606.14024)、[PixelUp](https://arxiv.org/abs/2608.02792) 和 [FRED](https://arxiv.org/abs/2612.06530)。本仓库尚未指定独立许可证。DINOv3 代码和权重适用其[官方许可](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)。
