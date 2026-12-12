# STEP

**STEP（STrataEdge-Pspnet）** 是本项目的多层边界感知语义分割网络，其核心架构为 **StrataEdge-PSP**。Strata 指逐位置融合 DINOv3 第 3、6、9 层的特征，Edge 指用边界监督细化分类图，PSP 指保留 PSPNet 的金字塔池化。主模型对应代码中的 `dice`；`dice_guided` 额外启用 RGB 引导修正。`base` 是只取最后一层的原始 PSP 对照，`dual` 将基线和主模型两个头的预测等权平均。

项目使用 DINOv3 ViT-S/16（LVD-1689M）和 PSPNet 的 1、2、3、6 级金字塔池化。两种训练协议共用官方 VOC2012 val 的 1,449 张图像，分别报告指标和权重。[仅 VOC train，1,464 张](RESULTS.md) · [VOC + SBD trainaug，10,582 张](TRAINAUG.md)

## 单图目标检测与语义分割 Demo

[demo.py](demo.py) 把彩色语义掩码和检测框叠加到同一张原图。DINOv3 ViT-S/16 + PSPNet 负责 VOC 的 20 个前景类别和背景；Torchvision Faster R-CNN ResNet-50 FPN V2 的 COCO_V1 权重提供实例框、类别和检测置信度。同一 VOC 类的框和掩码使用同一颜色。检测器支持额外的 COCO 类别，这些类别可以有框而没有对应的语义掩码。[检测器官方说明](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)

完成环境安装，准备根目录的 DINOv3 权重和 trainaug 的 `runs/trainaug/dice/head.pt`，运行：

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py demo.py 'input.jpg' 'output.png' --mask 'mask.png' --json 'objects.json'
```

下面的示例使用 VOC2012 val 图像 `2007_000799`。在本项目的数据布局下可直接复现预览图。

```powershell
& $py demo.py 'data/images/VOCdevkit/VOC2012/JPEGImages/2007_000799.jpg' 'runs/demo/overlay.png' --voc-only --mask 'runs/demo/mask.png' --json 'runs/demo/objects.json'
```

`output.png` 是原图大小的合成图；可选的 `mask.png` 保留 VOC 类别索引，`objects.json` 保留未取整的检测得分和原图像素坐标 `[x1,y1,x2,y2]`。默认置信度阈值为 0.5。使用 `--threshold 0.7` 可筛掉低分框，`--voc-only` 可只画 VOC 20 类，`--opacity 0.3` 可降低掩码透明叠加的强度。默认分割模型为 trainaug 的单尺度 dice_guided；`--run-root runs` 可切换为 1,464 张训练的权重。首次运行会下载约 175 MB 的官方检测权重，也可用 `--detector-weights PATH` 指定已下载的权重。检测器只用于 Demo，分割指标由分割模型独立计算。

![VOC2012 验证图中马与人的检测框、置信度和语义分割](results_trainaug/demo.png)

[示例检测框与置信度](results_trainaug/demo.json) · [示例分割掩码](results_trainaug/demo_mask.png)

## 数据与权重

- 默认从项目的 `data/` 读取数据，也可设置环境变量 `VOC_ROOT` 指向自己的数据根目录。本机 `data/` 是指向 `E:/datasets/VOC` 的目录联接。按 `ImageSets/Segmentation/{train,val}.txt` 划分，训练 1,464 张、验证 1,449 张，ID 无交集。标准目录可采用 `data/VOCdevkit/VOC2012/` 或直接让 `VOC_ROOT` 指向 VOC2012。对现有 Ultralytics 下载布局也可按 ID 找回散落的 JPEG。此次所有 2,913 张 JPEG 和对应的 2,913 个掩码的 CRC32 均逐文件匹配本机 VOC2012 trainval 原始压缩包。
- 保留语义类别索引，背景为 0，前景为 1–20，255 从损失与指标中排除。原协议只用 VOC train 掩码。扩充协议保留全部 VOC train 标注，再从 SBD 补充 9,118 张。数据准备脚本检查图像与掩码尺寸、类别取值和清单。
- 官方预训练权重 `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` 放在本目录。SHA-256 为 `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`。将该文件放入本地工作区后，加载程序核对哈希并严格匹配 state dict。[DINOv3 官方仓库](https://github.com/facebookresearch/dinov3)
- 直接使用现有 `dinov3-pspnet/models.py` 的 PSP 解码器与同仓库内的 DINOv3 源码。迁移本项目时保留该子目录，或从下列提交检出到同名目录。[上游实现与固定版本](https://github.com/slowroedeer/dinov3-pspnet/tree/55e49d9d49f3933c94578687ba29cbd698f16859) · [PSPNet 论文](https://arxiv.org/abs/1612.01105)

## 新环境安装

在项目根目录运行。实验使用 64 位 Python 3.13、支持 CUDA 12.8 的 NVIDIA 驱动和 RTX 4060 Laptop GPU 8 GB。Git 用于获取指定版本的上游源码。requirements.txt 固定 PyTorch、torchvision、NumPy、Pillow 版本，并指定 CUDA wheel 的索引。下列命令在项目内新建环境，无需激活。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py setup_backbone.py
& $py -m pip check
& $py -c "import torch; print(torch.__version__, torch.cuda.get_device_name())"
```

Linux 可用 `python3.13 -m venv .venv` 创建环境，通过 `.venv/bin/python` 执行相同的 Python 命令。本轮实际验证平台为 Windows。首次复现还需将授权取得的 DINOv3 权重放在项目根目录，准备 VOC 数据，必要时设置 `$env:VOC_ROOT`。代码、配置和轻量评测证据适合随 GitHub 仓库分发；本地环境、数据、上游检出目录、运行缓存和模型二进制由根目录 .gitignore 排除。

## 仅 VOC train 的训练与评估

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py voc_data.py
& $py experiment.py base
& $py experiment.py fusion
& $py experiment.py boundary
& $py experiment.py dice
& $py adapt.py
& $py adapt.py --lora
& $py presence.py
& $py evaluate_reference.py --grid square --heads base fusion boundary augmented adapted context dice
& $py evaluate_reference.py --grid square --tta --heads base boundary context dice --dual
& $py evaluate_reference.py --grid center --tta --heads base fusion boundary augmented adapted context dice --dual
& $py evaluate_reference.py --deeplab --grid square
& $py evaluate_reference.py --heads lora --grid square --tta
& $py evaluate_reference.py --heads lora --grid center --tta
& $py summarize_runs.py
```

冻结阶段缓存 512×512 图像的四层特征，合计约 10 GB，避免在每轮训练中重复执行相同的骨干前向。第 12 层缓存与官方 `forward_features` 去除 CLS 和寄存器 token 后的结果经数值校验。缓存对应固定数据与权重，修改输入图像或预处理后须重新生成缓存。第二阶段直接读取 RGB 图像做在线增强。

| 运行名 | 解码器及训练方式 |
|---|---|
| base | 第 12 层特征进入上游 PSP 解码器，骨干冻结 |
| fusion | 第 3、6、9 层分别投影到 64 通道，在每个空间位置学习跨层 softmax 权重，融合后以残差方式加入第 12 层，再送入相同的 PSP |
| boundary | 用融合特征和 PSP 粗分类图生成 4 倍子像素特征，由预测边界概率控制 21 类残差修正；输出步长从 16 降至 4 |
| dice、dice_guided | 与 boundary 使用相同的初始化、预算和数据，增加权重为 0.3 的前景类 soft Dice 辅助损失，在 128×128 网格上对出现的前景类等权求均值；dice_guided 在该模型输出上做 RGB 引导修正 |
| dual、dual_guided | 原始头与 Dice 边界头共享一次骨干前向，每个视图将两个头的概率等权平均；dual_guided 额外使用 RGB 引导。解码头数量计为两个 |
| augmented | 从 boundary 的第 16 轮权重继续训练，加入图像级随机裁剪、翻转、亮度和饱和度增强，保持骨干冻结 |
| adapted | 与 augmented 从相同权重出发，使用完全相同的图像增强和样本顺序，同时微调最后两个 Transformer block |
| lora | 与 augmented、adapted 使用同一个已训练边界头、样本顺序、图像增强、语义与边界损失，以及 6 轮追加预算。在第 11、12 个 block 的 Q、V 投影中各加入独立 rank-8、alpha-16 更新，固定原始骨干权重。头与适配器学习率均从 0.00008 线性下降。低秩更新增加 24,576 个骨干可训练参数 |
| context | 在冻结骨干的 boundary 模型上增设图像级类别存在性判断，用它抑制当前图像中缺乏证据的前景类别 |
| boundary_guided、guided、context_guided | 分别在 boundary、adapted、context 的输出端加入同一个 RGB 引导滤波步骤，均无额外训练参数 |

前三组均从头训练解码器 16 轮，batch 8，seed 42。使用相同的 FP16 缓存、特征和标签同步水平翻转、AdamW、50 步学习率预热、初始学习率峰值 0.0003 和多项式衰减。在 256×256 网格计算语义交叉熵。边界头在 128×128 网格增加 0.15 倍带正样本重加权的二元交叉熵。水平或垂直方向距离不超过 2 个网格、类别不同且两端均有效的像素构成正样本。这样可以跨过窄的 void 分隔带取得边界监督。增强与微调组各追加 6 轮、batch 6，头部和解冻层初始学习率分别为 0.00008、0.000008，线性衰减至初值的 10% 附近。所有实验都使用预定末轮权重进行评估。

## 单图推理

```powershell
& $py predict.py 'input.jpg' 'prediction.png' --model dice_guided
& $py predict.py 'input.jpg' 'center_prediction.png' --model dual --center --tta
```

输出为与原图同尺寸的 VOC 调色板 PNG，可按像素索引读取类别。加 `--tta` 可在整图上做五尺度加翻转预测；加 `--center` 则输出 512×512 中心裁剪区域。部署默认的 dice_guided 需要官方骨干权重和 `runs/dice/head.pt`。双头方案另需 `runs/base/head.pt`。boundary_guided 需要官方权重和 `runs/boundary/head.pt`；context_guided 在此基础上另需 `runs/presence/presence.pt`。adapted 或 guided 需要官方权重、`runs/adapted/head.pt` 和 `runs/adapted/tail.pt`。单图推理无需特征缓存或数据集标签。

## 类别与边界的两步修正

LoRA 的单图推理可用 `--model lora`，需官方骨干、`runs/lora/head.pt` 和 `runs/lora/adapter.pt`。加载时把低秩增量合并到被冻结的 Q、V 投影。模型可以沿用上面的 `--tta`、`--center` 开关。

类别分支只使用官方 train 掩码生成 20 维图像级多标签。局部分支对最后一层 patch 特征计算 20 个类别得分，并对每类最高的约 1/64 个位置取均值。全局分支读取 patch 特征的均值和标准差，补充整图语义。两路相加得到类别存在概率，各前景类别的对数概率以 −5 为下限加到它的分割 logit，背景偏置为零。该分支增加 141,448 个可训练参数。先用训练集内划出的 244 张诊断图像级 mAP，再在全部 1,464 张上独立重训。在验证集推理时，类别存在概率完全由输入图像预测，像素标注仅用于评分。

RGB 修正在四分之一分辨率的 7×7 邻域中拟合从 RGB 到类别概率的线性映射，协方差正则为 0.0025。将局部系数恢复到 512×512，用原分辨率的输入颜色重建概率，最后混合 80% 修正概率和 20% 原始概率。多尺度模式只在十视图概率合并后执行一次。类别先验使用可训练的全局语义，RGB 引导使用图像本身的颜色边缘，二者的贡献可通过 context、boundary_guided 和 context_guided 单独对比。[引导滤波原理](https://people.csail.mit.edu/kaiming/eccv10/index.html)

## 评测口径

- 全图单尺度将整图双线性缩放至 512×512，标签最近邻缩放，基线与改进共享输入像素。原图口径把全图 logits 恢复至原始高宽后取 argmax，再与原始标注对齐。
- 中心裁剪口径将短边缩放至 512，再取居中 512×512，与 dinov3seg 公开验证代码对应。五尺度加翻转分别使用 256、384、512、640、768 边长和各自的水平翻转，逆变换后累加类别概率。推理增强每图需执行十次骨干前向。[参考评估代码](https://github.com/260653274/dinov3seg/blob/e7ab9d3e6325658b202153859914e70f16c028cf/eval.py)
- 先累加全验证集的 21×21 混淆矩阵，再计算含背景的 mIoU、pAcc、平均类别召回率 mAcc 和逐类 IoU。边界带 mIoU 使用相同的类别公式，仅计入距离最多 8 个像素的水平或垂直相异类别有效端点。这是本项目的局部诊断指标，与标准 Boundary IoU 定义不同。
- `runs/<运行名>/` 保留训练配置、日志与解码头。评测 JSON 中的 IoU、准确率均用百分数表示，混淆矩阵行为真实类别、列为预测类别。`*_counts.npy` 按验证清单保存每张图像每类的交集、预测像素数和真实像素数。
