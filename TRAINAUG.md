# STEP · VOC2012 + SBD trainaug 实验

本实验保持 DINOv3 ViT-S/16、PSPNet、VOC2012 val 和评价代码一致，比较扩大训练标注集前后的效果。下文的模型名称与 [1,464 张 VOC train 实验](RESULTS.md) 一致。

## 数据划分

取 VOC2012 train、SBD train 和 SBD val 的 ID 并集，再减去全部 VOC2012 val。重叠的训练样本优先采用 VOC 官方掩码，额外样本读取 SBD 的 `GTcls.Segmentation`。SBD 中含有 VOC val 图像，故须先按 VOC 清单排除。脚本验证生成的有序训练 ID 与公开 10,582 张 trainaug 清单的 SHA-256 一致，并按 JPEG 文件内容核对训练集与验证集重复项。[SBD 档案](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/) · [参考 trainaug 名单](https://github.com/DrSleep/tensorflow-deeplab-resnet/blob/master/dataset/train.txt) · [Torchvision 对拆分的说明](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.SBDataset.html)

本机 SBD 共 11,355 个唯一 ID。其中 1,103 个属于 VOC2012 val，另外 1,134 个已有 VOC train 官方标注。剩余 9,118 个 SBD 样本与 1,464 个 VOC train 样本组成 trainaug；1,449 个 VOC val 样本全部用于验证。训练集与验证集的 ID 交集和相同 JPEG 字节内容的交集均为零。[划分核验](results_trainaug/dataset_audit.json) · [训练 ID](results_trainaug/train_ids.txt) · [验证 ID](results_trainaug/val_ids.txt)

## 模型、训练与评测

从同一份 LVD-1689M 权重出发，冻结骨干，分别随机初始化并训练原始 PSP 头（base）和多层融合、边界监督与前景 Dice 头（dice）。训练均为 16 轮、batch 8、seed 42，使用同一 512×512 缓存与特征翻转。两组使用预先指定的末轮权重。dual 在推理时共享骨干，对这两个头的概率等权平均；guided 表示概率图经过原有 RGB 引导修正。

本轮训练集规模与优化步数同时增加。固定 16 轮时，1,464 张组每轮 183 步，10,582 张组每轮 1,323 步。训练效果的差异包含新增标注和额外更新两方面。验证包括全图缩放、原图标注、中心裁剪三种像素网格，均保留单尺度与五尺度加水平翻转两套结果。所有 mIoU 都从整个验证集的 21 类混淆矩阵计算。

## 结果

| 模型 | 全图单尺度 mIoU | pAcc | mAcc | 边界带 mIoU | 全图十视图 mIoU | 中心单尺度 mIoU | 中心十视图 mIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| base（原始 PSP 头） | 83.25 | 96.29 | 91.14 | 56.13 | 83.61 | 83.66 | 83.92 |
| dice（StrataEdge-PSP） | 83.39 | 96.33 | 91.16 | 59.86 | 83.67 | 83.76 | 83.82 |
| dice + RGB 引导 | 83.67 | 96.42 | 91.19 | 62.06 | 83.62 | 84.01 | 83.82 |
| dual（base 与 dice 等权） | 83.76 | 96.42 | 91.36 | 58.99 | 84.07 | 84.08 | 84.14 |
| dual + RGB 引导 | 83.92 | 96.48 | 91.28 | 61.19 | 83.96 | 84.21 | 84.05 |

扩大训练标注后，各协议整体 mIoU 相对 1,464 张组下降 1.1 至 2.6 个百分点，中心裁剪口径降幅最大。[逐协议对比](results_trainaug/vs_voc1464.csv) 固定 16 轮时 10,582 张组每轮 1,323 步，约为 1,464 张组每轮 183 步的 7.2 倍，收益却为负，说明差距来自 SBD 掩码噪声与分布差异，而非更新量不足。收敛曲线支持这一判断：训练损失从 0.493 单调降到 0.155，但 VOC 验证 mIoU 在第 8 轮达到 83.76 后不再系统性上升，末轮为 83.39。[收敛数据](results_trainaug/convergence.json)

边界机制在两个数据规模下方向一致：单尺度下 dice 相对 base 提高 0.14 点，边界带提高 3.73 点（56.13 → 59.86），叠加 RGB 引导后边界带升至 62.06。逐类看，椅子 +3.26、盆栽 +1.85、鸟 +1.62、自行车 +1.20、羊 +1.16，损失集中在餐桌 −3.45、船 −2.45，改善集中在细长或铰接结构，与轮廓监督的定位作用一致。[逐类数据](results_trainaug/per_class.csv) · [配对区间](results_trainaug/paired_ci95.csv)

十视图口径下 dual 在 trainaug 各协议中最高（整图 84.07、中心 84.14），与 1,464 张组结论一致。RGB 引导在单尺度下改善轮廓，多视图平均后收益反转，因此保留为独立可选步骤。单尺度双头加 RGB 引导的整图 mIoU 为 83.92，中心单尺度为 84.21。[完整指标](results_trainaug/metrics.csv)

## 本地复现

先按 [README](README.md) 准备项目环境、原始 VOC 数据和骨干权重。在 PowerShell 中运行 `./run_trainaug.ps1 -SbdRoot 'E:/datasets/SBD'` 即可依次完成数据核验、训练、验证和汇总。分步命令如下。`voc_data.py` 生成官方划分的特征缓存，已有该缓存可复用。trainaug 的 512 特征与标签缓存约需 36 GB（十进制），VOC 官方 train/val 缓存另需约 10 GB。通过 `--cache` 可更改训练缓存位置。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py voc_data.py
& $py trainaug.py --sbd 'E:/datasets/SBD'
& $py experiment.py base --cache runs/trainaug/features512 --output-root runs/trainaug --resume
& $py experiment.py dice --cache runs/trainaug/features512 --output-root runs/trainaug --resume --stream-cache --snapshot-epochs 8 12 14 15
& $py check_convergence.py
& $py evaluate_reference.py --run-root runs/trainaug --heads base dice --dual --grid square --tta --batch 6
& $py evaluate_reference.py --run-root runs/trainaug --heads base dice --dual --grid center --tta --batch 6
& $py summarize_trainaug.py
& $py predict.py input.jpg mask.png --run-root runs/trainaug --model dice_guided
```

`--sbd` 指定 SBD 的本地存储目录，首次运行会下载 Berkeley 压缩包并验证 MD5。本机使用项目自己的 `.venv`。模型权重、日志与特征保存在 `runs/trainaug/`，轻量数据清单和指标在 `results_trainaug/`。原实验权重保存在 `runs/base/`、`runs/dice/` 等目录，原实验指标在 `results/`。
