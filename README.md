# STEP — STrataEdge-Pspnet

![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/pytorch-2.11%20%2B%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/task-semantic%20segmentation-4B8BBE)
![Dataset](https://img.shields.io/badge/dataset-PASCAL%20VOC2012-2E7D32)

**Language**: Python 3.13 · **Framework**: PyTorch 2.11 + torchvision · **Backbone**: DINOv3 ViT-S/16 (frozen)

**StrataEdge-PSP** 是一个基于 **DINOv3 ViT-S/16** 骨干与 **PSPNet** 金字塔池化解码器的图像语义分割网络，
在标准 PSP 头之上加入两项改进：**Strata**（跨层特征融合）与 **Edge**（边界监督）。

- **Strata**：逐位置加权融合 DINOv3 第 3、6、9 层特征，残差注入第 12 层，为 PSP 解码器补充浅层细节；
- **Edge**：由 PSP 粗分类与多层细节共同生成步长为 4 的边界分支，用边界概率控制类别残差修正，并加入前景 soft Dice 辅助损失；
- **PSP**：保留 PSPNet 的 1、2、3、6 级金字塔池化这一核心结构。

主模型对应代码中的 `dice`；`dice_guided` 在其输出上额外做 RGB 引导滤波修正；`base` 是只取最后一层特征的原始 PSP 对照；`dual` 将 base 与 dice 两个头的概率等权平均。骨干冻结，只训练约 399 万个解码器参数。

## 核心结果

PASCAL VOC2012（1,464 train / 1,449 val，21 类）全图单尺度：

| 模型 | mIoU | pAcc | mAcc | 边界带 mIoU |
|---|---:|---:|---:|---:|
| 原始 DINOv3 + PSPNet（base） | 84.53 | 96.78 | 91.23 | 54.84 |
| **StrataEdge-PSP（dice）+ RGB 引导** | **85.02** | **96.93** | 91.24 | **61.13** |

对齐公开方法的中心裁剪 + 五尺度翻转下，共享骨干的双头配置达到 **86.72%**（公开参考 86.68%）。
边界带 mIoU 从 54.84% 提升到 61.13%，增益主要来自轮廓定位。
完整协议见 [RESULTS.md](RESULTS.md)（VOC）与 [TRAINAUG.md](TRAINAUG.md)（VOC+SBD trainaug）。

## 消融与完整指标

### VOC2012 全图单尺度消融

| 模型与增量 | mIoU | pAcc | mAcc | 边界带 mIoU | 原图 mIoU |
|---|---:|---:|---:|---:|---:|
| DeepLabV3–ResNet101（COCO+VOC 权重） | 78.65 | 95.14 | 88.06 | 60.01 | 78.61 |
| 原始 DINOv3 + PSPNet | 84.53 | 96.78 | 91.23 | 54.84 | 84.40 |
| 多层融合（Strata） | 84.56 | 96.80 | 91.29 | 56.75 | 84.43 |
| 多层融合 + 边界分支（Strata+Edge） | 84.39 | 96.79 | 91.12 | 57.25 | 84.29 |
| 上一行 + RGB 引导 | 84.67 | 96.88 | 91.04 | 60.22 | 84.58 |
| 边界分支 + soft Dice | 84.68 | 96.84 | 91.28 | 58.15 | 84.59 |
| **边界分支 + soft Dice + RGB 引导** | **85.02** | **96.93** | **91.24** | **61.13** | **84.95** |

### VOC+SBD trainaug（10,582 张）完整指标

| 模型 | 全图单尺度 | 全图十视图 | 中心单尺度 | 中心十视图 |
|---|---:|---:|---:|---:|
| base | 83.25 | 83.61 | 83.66 | 83.92 |
| dice（StrataEdge-PSP） | 83.39 | 83.67 | 83.76 | 83.82 |
| dice + RGB 引导 | 83.67 | 83.62 | 84.01 | 83.82 |
| dual | 83.76 | 84.07 | 84.08 | 84.14 |
| dual + RGB 引导 | 83.92 | 83.96 | 84.21 | 84.05 |

trainaug 整体较 1,464 张组低 1.1–2.6 个百分点；逐协议对比见 [TRAINAUG.md](TRAINAUG.md)。

## 可视化

### 单图 Demo

![overlay 与 mask 并排](figures/demo.png)

左：检测框 + 语义分割叠加；右：VOC 类别掩码。检测框来自 Torchvision Faster R-CNN R50-FPN-V2（仅演示用）。

### 定性对比

![六张验证图的输入、真值、基线与 StrataEdge-PSP 对比](figures/examples.jpg)

### 训练与收敛

![VOC / trainaug 的 base 与 dice 训练 loss](figures/loss_curves.png)

![trainaug dice 的 train loss 与 val mIoU](figures/convergence.png)

### 逐类与口径对比

![dice 相对 base 的逐类 IoU 变化](figures/per_class_delta.png)

![各模型在四种评测口径下的 mIoU](figures/model_comparison.png)

## 方法概览

| 运行名 | 解码器及训练方式 |
|---|---|
| base | 第 12 层特征进入上游 PSP 解码器，骨干冻结 |
| fusion | 第 3、6、9 层投影到 64 通道，逐位置 softmax 加权融合后残差注入第 12 层，再送入 PSP |
| boundary | 融合特征 + PSP 粗分类生成 4 倍子像素边界分支，输出步长 16 → 4 |
| dice / dice_guided | 与 boundary 同初始化、预算与数据，加权重 0.3 的前景 soft Dice；dice_guided 再叠加 RGB 引导 |
| dual / dual_guided | base 与 dice 共享一次骨干前向，两个头概率等权平均 |
| augmented / adapted / lora | 从 boundary 末轮继续训练 6 轮，分别冻结、微调末两 block、末两层 Q/V 做 rank-8 LoRA |
| context | 冻结骨干上增设图像级类别存在性先验 |

## 安装

64 位 Python 3.13、CUDA 12.8 的 NVIDIA 驱动、RTX 4060 Laptop GPU 8 GB。项目内新建环境：

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py setup_backbone.py            # 检出固定版本的 DINOv3 源码
& $py -m pip check
& $py -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
```

生成图表另需 matplotlib：

```powershell
& $py -m pip install matplotlib
& $py make_figures.py              # 从 results/ 与 results_trainaug/ 重新生成 figures/
```

## 数据准备

代码全部使用相对路径：数据根目录由 `VOC_ROOT` 环境变量指定，默认读取项目内的 `data/` 目录；
SBD 目录由 `SBD_ROOT` 或 `trainaug.py --sbd` 指定，默认 `runs/sbd`。数据本身不随仓库分发。

```powershell
$env:VOC_ROOT = '你的 VOC 数据目录'      # 含 ImageSets/Segmentation/{train,val}.txt
& $py voc_data.py                        # 生成官方划分的冻结特征缓存
& $py trainaug.py --sbd '你的 SBD 目录'   # 生成 VOC+SBD trainaug 缓存与清单
```

VOC2012 train/val 各 1,464 / 1,449 张，ID 无交集；trainaug 为 VOC train + SBD 并集（10,582 张，扣除 VOC val）。
骨干权重 `dinov3_vits16_pretrain_lvd1689m-08c60483.pth`（SHA-256 `08c60483…41d`）需从 [DINOv3 官方仓库](https://github.com/facebookresearch/dinov3) 取得后放在项目根目录。

## 训练、评测与推理

```powershell
& $py experiment.py base
& $py experiment.py fusion
& $py experiment.py boundary
& $py experiment.py dice
& $py evaluate_reference.py --grid square --heads base fusion boundary dice --dual
& $py evaluate_reference.py --grid square --tta --heads base dice --dual
& $py evaluate_reference.py --grid center --tta --heads base dice --dual
& $py summarize_runs.py

& $py predict.py 'input.jpg' 'prediction.png' --model dice_guided
& $py demo.py 'input.jpg' 'overlay.png' --voc-only --mask 'mask.png' --json 'objects.json'
```

trainaug 一整套可用 `./run_trainaug.ps1`（内部同样只用相对路径）一步完成数据核验、训练、验证与汇总。
详细命令与评测口径见 [RESULTS.md](RESULTS.md) 与 [TRAINAUG.md](TRAINAUG.md)。

## 模型权重

已训练的头部/适配器权重托管在 HuggingFace，可按需下载：

<https://huggingface.co/HF0722/STEP>

下载对应 `.pt` 后放入 `runs/<运行名>/` 即可复现相应指标（骨干权重仍须从 DINOv3 官方获取）。
仓库根目录的 `.gitignore` 排除了数据、缓存与权重二进制，代码、配置与轻量评测证据适合直接分发。

## 复现说明

- 所有脚本用 `Path(__file__).resolve().parent` 定位项目根，不依赖绝对路径；
- 训练固定 `seed 42`、16 轮、batch 8、AdamW（峰值 3e-4、50 步预热、多项式衰减），全部使用预定末轮权重评测；
- 冻结阶段缓存 512×512 的四层特征（约 10 GB），可复用；修改数据或预处理后须重新生成；
- 逐图配对 bootstrap 按图像重采样 2,000 次估计验证集抽样不确定性。

## 引用与许可

- [DINOv3](https://github.com/facebookresearch/dinov3)（骨干）
- [PSPNet: Pyramid Scene Parsing Network](https://arxiv.org/abs/1612.01105)
- [slowroedeer/dinov3-pspnet](https://github.com/slowroedeer/dinov3-pspnet)（上游 PSP 解码器与固定版本）

本仓库代码遵循其依赖的相应许可；DINOv3 骨干权重请遵守 Facebook 的授权条款。
