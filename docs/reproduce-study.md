# 补充实验复现

先读[实验设计与类别映射](study-design.md)。所有命令均在项目根目录的 PowerShell 中执行。只复核统计时使用任一已安装 NumPy 的 Python 环境即可。以下离线命令不下载图片、不创建模型，也不需要 GPU。

```powershell
python -m tools.study.report
python -m tools.study.report --classes coco_rem --region b8
python -m tools.study.report --classes kitti --region grid
```

`report` 重新计算各模型的 mIoU 和配对区间，并与 [summary.json](../results/study/summary.json) 核对。按图像而非按像素抽样。各次重采样均汇总类别计数后计算 IoU，分母为零的类跳过。`--classes` 输出逐类真实像素数、带有该类标注的图像数以及各模型的 IoU，对三组主权重还输出相对基线的逐类差值和区间。COCO 两套标注按相同顺序、相同的抽样索引计算增益之差。区间未做多重比较校正。

## 从权重重新评分

先按[主页](../README.md)准备虚拟环境、上游源码和 ViT-S/16 预训练权重。将三组最佳权重放入 `weights/`，用下列命令校验。VOC 官方 train/val 可放在 `data/VOCdevkit/VOC2012` 或用 `VOC_ROOT` 指定。需要 640 × 640 的批量 8 前向，分批方式改变时少量像素的最大分类分数可能会变化。

```powershell
python -m pip install -r requirements-study.txt
python -m tools.verify --weights weights --bootstrap
python -m tools.study.run voc
```

完整 VOC 评测会逐图核对三个未干预模型的全图、8 像素带的逐类真阳性数、预测像素数和真实像素数，要求与 [原始计数](../results/voc640/experiments) 一致。干预只重新执行分割头，使用同批次、同一主干输出。各干预结束立即移除钩子，首批恢复原始输出后重新检查预测。

## 外部数据

将下列文件放在同一数据根目录。表中路径相对该目录，`$external` 可改为本机路径。原始图片和标签遵循各数据集的使用条款。

| 来源 | 需要的文件 |
|:---|:---|
| [COCO 2017 Val](https://cocodataset.org/#download) | `coco/val2017/*.jpg` 和 `coco/annotations/instances_val2017.json` |
| [COCO-ReM Validation](https://cocorem.xyz/) | 解压[验证集标注压缩包](https://huggingface.co/datasets/kdexd/coco-rem/resolve/main/instances_valrem.json.zip)至 `coco_rem/instances_valrem.json`，复用上行图片 |
| [KITTI Semantic](https://www.cvlibs.net/datasets/kitti/eval_semseg.php?benchmark=semantics) | `kitti/training/image_2/*_10.png` 和 `kitti/training/semantic/*_10.png`，均为 000000–000199 |

```powershell
$external = "data/external"
python -m tools.study.data $external
python -m tools.study.run transfer --root $external
python -m tools.study.run aspect --root $external
```

如果已有 COCO 验证图与实例标注，直接复用即可。KITTI 只需要配对的左目图和像素标签，文件名与编号要逐张一致。[数据核对记录](../results/study/transfer.json)列出本次所用标注文件、解码后 RGB 和转换后标签的摘要，可用于核对已有副本。

`tools.study.data` 解码原始多边形和 RLE，按原图尺寸生成临时类别图，写入 `runs/study/labels/`。COCO 两组标签共用一张原图，按 ID 升序处理。KITTI 使用原始类别 ID，不读彩色可视化标签。输入图像用双线性插值，类别图用最近邻插值。KITTI 将完整横向图像直接缩放到正方形，沿用 VOC 输入协议，可能改变目标长宽比。额外的 `aspect` 检查将宽度固定为 640，按原始长宽比缩放，在标准化后沿竖直方向居中补零。前向后裁除补边对应的分数，再插值到原先的 640 × 640 评分网格并取最大类别。两种输入共用一套标签和评分区域。保比例条件会减少输入中实际图像所占的行数。

筛查训练集和评测集的重合时，对解码后 RGB 及尺寸做 SHA-256 比对，并用 17 × 16 灰度缩略图筛查近重复。水平灰度梯度哈希的 256 位中至多 16 位不同，且灰度平均绝对差不超过 6 时列为候选。该检查不能排除裁剪、几何变换或未知的预训练数据重合。

## 独立重训门控对照

使用独立输出目录，保留 STEP-C 在第 40 轮的原始权重作共享门对照。每个新模型均从相同的预训练骨干开始。首条命令只在本段生效，在下方调用评测前要还原环境变量。

```powershell
$previous = $env:STEP_RUNS_ROOT
try {
    $env:STEP_RUNS_ROOT = "runs/gates42"
    foreach ($mode in "none", "shift", "residual", "separate") {
        python -m step.train query4 --gate $mode --save-epoch 40 --resume
        if ($LASTEXITCODE -ne 0) { throw "Gate training failed" }
    }
} finally {
    $env:STEP_RUNS_ROOT = $previous
}
python -m tools.study.run gates --training runs/gates42
```

默认输出写入 `runs/study/results/`，独立于 `results/study/` 中的报告记录。运行 `gates` 时读取每个对照的 `best.pt` 和 `epoch40.pt`，最佳轮次恰好是 40 时只评分一次。先用验证集整体 mIoU 选轮，再用不读取冻结层缓存的整网前向复核，差异超过 0.01 个百分点会报错。原版共享门直接复用已核对的逐图统计。训练可在完整轮次结束后中断，带 `--resume` 会恢复优化器、梯度缩放器及随机状态。本次 `none` 在第 10 轮后保存并暂停，完成固定权重评测后从第 11 轮恢复。每个对照的 60 轮记录均连续，每轮有 244 个训练批次。

## 追加诊断与汇总

以下两条推理命令对应[追加问题](study-design.md)。第一条只需要原版 STEP-C 和 VOC，分别把门控乘数设为 1 或把分支修正量设为 0。第二条读取上文生成的 `transfer` 与 `gates` 记录、外部标签缓存和重训权重，复用 STEP-C 原始逐图计数，给其余四组对照评分。外部数据只测 640 × 640 方形输入。这里比较全图、8 像素带和带外 mIoU，不重算轮廓 F1。

```powershell
python -m tools.study.run switches
python -m tools.study.run gate-transfer --root $external --training runs/gates42
python -m tools.study.report --root runs/study/results --save
```

最后一条命令从已有的分组生成汇总文件。只复现部分实验时，汇总也只包含已完成的分组。去掉 `--save` 可重算并核对该文件。

### 复核 KITTI 的大面积误报

KITTI 按文件编号从 0 开始升序存放，以预测为“人”的像素数减去其中正确的像素数得到误报数。用无门对照的 VOC 最佳轮找出前三张，再在同三张图上比较另外两份检查点。这个诊断是在看到评分差距后进行的，未剔除任何帧。

```powershell
@'
from pathlib import Path
import numpy as np
from tools.study.report import read_counts

meta, arrays = read_counts(Path("results/study/gates42_kitti"))
fp = {}
for name in ("none", "none_e40", "shared"):
    values = arrays[name + "__grid"][:, :, 15]  # person, including riders
    fp[name] = values[:, 1] - values[:, 0]
top = np.argsort(-fp["none"])[:3]
print([f"{i:06d}_10" for i in top])
for name, values in fp.items():
    print(name, values[top].tolist(), values[top].sum(), values.sum())
'@ | python -B -
```

## 重绘配对区间图

绘图是可选步骤。已用 Matplotlib 3.10.0 和 Times New Roman 生成补充报告的两张图。默认读取归档的 `summary.json`。如需画出自己复现的结果，可指定 `--summary runs/study/results/summary.json`，并用 `--out` 指定文件名前缀。

```powershell
python -m pip install matplotlib==3.10.0
python -m tools.study.figure --out runs/study/figures/transfer
python -m tools.study.figure --view gates --out runs/study/figures/gates
```

## 统计文件说明

- [结果目录](../results/study)按 `voc`、`coco`、`coco_rem`、`kitti`、`kitti_aspect` 和 `gates42` 分开保存。`run.json` 记录权重摘要、选轮、图像数量和计数文件摘要。未发布消融权重，重训可能受 GPU 非确定性影响。
- `gates_fixed` 保存推理时的门控和分支干预。`gates42_coco`、`gates42_coco_rem`、`gates42_kitti` 为四组重训对照的外部评测。报告检查每个检查点的选择、摘要和对应的 STEP-C 逐图计数。
- 每份 `counts.npz` 中，`模型名__grid`、`模型名__b8` 等数组的形状是图像数 × 3 × 21，依次为真阳性、预测和真实类别支持量。KITTI 保留 VOC 索引，未使用的 15 个类别计数均为零。非边界区间由全图计数减去边界计数得到。
- `__changes` 的两列为边界带内改对和改错的像素数。两版 STEP 与 DINOv3 + PSPNet 比，干预项与未干预的本模型比。两者都错但预测类别不同的像素不计入这两列。
- `__contour` 的四列依次为匹配到标注的预测轮廓数、预测轮廓数、匹配到预测的标注轮廓数、标注轮廓数。先在有效四邻域找出异类相邻像素，再保留有前景类别的一侧。预测轮廓与同类标注轮廓在横纵方向均相距不超过 2 像素即算匹配。双向独立判断，允许多对一。全数据集汇总精确率与召回率后取调和平均。这个定义是项目内的轮廓指标。
- `__gate` 存储 160 × 160 边界监督网格上带内、带外的有效像素数、各门概率之和及两门概率差绝对值之和。单门最后一项为零。该监督网格与最终评分的 640 × 640 网格不同。
- `film` 取 16 个查询位置与 48 个通道的调制输出，按通道求位置均值。`mean_rms` 是这些均值的均方根，`varying_rms` 是原参数减去通道均值后的均方根。`constant_pct` 为前者的平方除以二者的平方和，再乘以 100。γ 和 β 分别统计。
- `foreground_band` 按有真实支持量的前景类别统计带内 IoU 严格提高的类别数、平均增益和依次少计一个类别后的最小平均增益。所有类别的假阳性和假阴性仍在原图上计算。
- `summary.json` 中 `r4_8` 表示 8 像素带去掉 4 像素带，`_e40` 表示固定第 40 轮，`rem_minus_coco_gain` 表示换标注后的相对基线增益变化，`aspect_minus_square_gain` 表示 KITTI 保比例补边后相对基线增益的变化。
