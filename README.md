# STEP

![Python 3.13.9](https://img.shields.io/badge/Python-3.13.9-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch 2.11.0](https://img.shields.io/badge/PyTorch-2.11.0-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![CUDA 12.8](https://img.shields.io/badge/CUDA-12.8-76B900?style=flat-square&logo=nvidia&logoColor=white)
![PASCAL VOC 2012 validation mIoU 88.21%](https://img.shields.io/badge/VOC%202012%20val-88.21%25%20mIoU-266784?style=flat-square)

**STEP（STrataEdge-Pspnet）** 在 DINOv3 ViT-S/16 和 PSPNet 上细化语义分割边界。它融合多层语义特征，引导浅层 RGB 分支提取细节，再用同一个边界概率控制采样位移和类别残差。

![从左至右为输入、人工标注、DINOv3 + PSPNet、STEP-C 和 STEP-ZC。标注中的灰色像素不计分。](docs/figures/comparison.png)

## 实验结果

PASCAL VOC 2012 验证集共 1,449 张图。三组均微调末 4 个 Transformer 块和最终 LayerNorm，采用 640 × 640 全图单尺度推理，单模型、无后处理。点击模型名可下载权重。

| 模型 | mIoU | 边界带 mIoU |
|:---|---:|---:|
| [DINOv3 + PSPNet](https://huggingface.co/HF0722/STEP/resolve/main/DINOv3-PSPNet.pt?download=true) | 87.58% | 62.80% |
| [STEP-C](https://huggingface.co/HF0722/STEP/resolve/main/STEP-C.pt?download=true) | 88.16% | **70.35%** |
| [STEP-ZC](https://huggingface.co/HF0722/STEP/resolve/main/STEP-ZC.pt?download=true) | **88.21%** | 70.29% |

**边界带仅占有效像素的 1.27%，却占 STEP-C 全图错分像素净减少量的 71.08%。** 与基线相比，STEP-C 和 STEP-ZC 的边界带错分像素分别减少 25.74% 和 25.47%，边界带 mIoU 分别提高 **7.55** 和 **7.49** 个百分点。两版在全部 21 类上的边界带 IoU 都有提高。

**STEP-C 比基线多约 16.4 万个可训练参数**，在 RTX 4060 Laptop GPU 上，单图前向耗时增加 1.25 ms，峰值显存增加 18.34 MiB。STEP-ZC 的可训练参数量与 STEP-C 相同。

**STEP-C** 为每个图像块内的 4 × 4 个查询提供相对坐标。**STEP-ZC** 在编码前将坐标置零，仍学习采样位移。两版整体 mIoU 相差 0.05 个百分点，边界带 mIoU 相差 0.06 个百分点。单次训练的结果不足以判定哪一版更好。

<details>
<summary>边界错分、逐图改善与边界外表现</summary>

| 指标 | DINOv3 + PSPNet | STEP-C | STEP-ZC |
|:---|---:|---:|---:|
| 边界带错分像素 | 1,524,356 | 1,132,051 | 1,136,169 |
| 边界带错分相对减少 | — | 25.74% | 25.47% |
| 边界带像素准确率 | 78.58% | 84.09% | 84.04% |
| 边界带外 mIoU | 88.45% | 88.72% | 88.77% |
| 边界带 IoU 提高的类别 | — | 21 / 21 | 21 / 21 |
| 边界带错分减少的图像 | — | 1,269 / 1,435 | 1,271 / 1,435 |
| 上述图像占比 | — | 88.43% | 88.57% |
| 全图错分像素净减少 | — | 551,938 | 652,961 |
| 其中来自边界带的净减少 | — | 392,305 | 388,187 |
| 边界带占全图净减少的比例 | — | 71.08% | 59.45% |

边界带取自真实标注。水平或垂直方向相距 1 至 8 像素、类别不同的两个有效像素都计入边界带。共有 7,117,096 个边界带像素，分布在 1,435 张图中，另 14 张图仅参与全图和边界带外统计。改善均相对基线计算，逐图比较只统计错分数严格减少的图像。

这里的比例按错分像素数计算。各区域的 mIoU 分别由各自的混淆矩阵计算，不能按像素占比相加。

</details>

<details>
<summary>原图尺寸评测、训练配置与 GPU 开销</summary>

| 指标 | DINOv3 + PSPNet | STEP-C | STEP-ZC |
|:---|---:|---:|---:|
| 原图尺寸 mIoU | 87.43% | 88.03% | 88.09% |
| 可训练参数 | 10.80 M | 10.96 M | 10.96 M |
| 单图 GPU 耗时 | 13.42 ms | 14.67 ms | 14.82 ms |
| 峰值显存 | 150.09 MiB | 168.43 MiB | 168.43 MiB |
| 训练名 | `psp4` | `query4` | `no_coord4` |
| 最佳轮次 | 55 | 40 | 40 |

原图尺寸评测仍输入 640 × 640 图像，将类别分数插值回原图尺寸后再取预测类别。所有 mIoU 均含背景，共 21 类，忽略标注 255。

[GPU 测量](results/voc640/latency.json)使用 RTX 4060 Laptop GPU、FP16 混合精度和单张合成输入。预热 25 次后测量 150 次，报告耗时中位数及 PyTorch 峰值已分配显存。计时包含上采样和类别选取，不含图像读取、解码和传输。

三组均使用官方训练集的 1,464 张图，种子 42，训练 60 轮，按验证集整体 mIoU 选择最佳轮次。固定检查点后，两版相对基线的边界带 mIoU 差值的 95% 配对区间均高于零，整体 mIoU 差值的区间均包含零。详见[评测协议和配对比较](docs/protocol.md)。

</details>

## 使用

准备 Python 3.13、Git 和支持 CUDA 12.8 的 NVIDIA 显卡，在仓库根目录执行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m tools.setup_backbone
```

从 [DINOv3](https://github.com/facebookresearch/dinov3#pretrained-models) 获取 ViT-S/16 的 LVD-1689M 权重，将 `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` 放在仓库根目录。[Hugging Face](https://huggingface.co/HF0722/STEP/tree/main) 上的检查点包含微调后的末 4 个块、最终 LayerNorm 和分割头。

以 STEP-ZC 为例，将 `image.jpg` 换成自己的图片。输出为原图尺寸的类别索引图和叠加图。

```powershell
New-Item -ItemType Directory -Force weights
Invoke-WebRequest https://huggingface.co/HF0722/STEP/resolve/main/STEP-ZC.pt -OutFile weights/STEP-ZC.pt
python predict.py image.jpg mask.png --checkpoint weights/STEP-ZC.pt --overlay overlay.png
```

## 复现

只复核结果时，安装 NumPy 后运行 `python -m tools.compare --bootstrap`。该命令从[逐图统计](results/voc640/experiments)重算分割指标、错分数和配对区间，读取已记录的 GPU 开销，无需权重或数据集。

评测或训练需要将 [VOC 2012 train/val](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/#data) 解压至 `data/VOCdevkit/VOC2012/`。下面两条命令可独立运行，第一条评测下载的权重，第二条从 DINOv3 预训练权重开始微调。

```powershell
python evaluate.py weights/STEP-ZC.pt
python train.py no_coord4 --evaluate
```

## 参考与许可

沿用 [DINOv3 + PSPNet](https://github.com/slowroedeer/dinov3-pspnet) 的解码器，设计参考 [ViT-Up](https://arxiv.org/abs/2606.14024)、[PixelUp](https://arxiv.org/abs/2608.02792) 和 [FRED](https://arxiv.org/abs/2612.06530)。本仓库尚未指定独立许可证。DINOv3 代码和权重适用其[官方许可](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)。
