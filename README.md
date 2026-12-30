# RSI-PatchCore

《深度学习》课程项目。实验用 PatchCore 的正常特征记忆库做了一次递归自我改进（RSI）的尝试。

建库时只有少量正常图像，后续又拿到一批经过复检的合格图像，应该把哪些特征补进记忆库？我的做法是先用当前的 PatchCore 检测这批图像。既然产品已经确认合格，模型仍然给出高异常分数的区域，就可能是初始样本没有覆盖到的正常外观。

每轮按最近邻距离从大到小选出 100 个局部特征，每张图最多取 10 个。将它们加入记忆库副本后，只有验证 AUROC 的增量严格大于 0.001（0.10 个百分点）才保留更新。下一批图像用上一轮实际保留的记忆库重新计算距离。这样，前一轮选了哪些特征，会影响后一轮的选择。整个过程共五轮，骨干网络参数保持冻结。

选点和回退的实现见 [src/controller.py](src/controller.py)。

## 实验结果

在 MVTec AD 的 Screw、Pill 和 Cable 上分别建库。下表为独立测试集的图像级 AUROC（%），最后一列为三个类别的算术平均值。

| 方法 | Screw | Pill | Cable | 平均 |
|---|---:|---:|---:|---:|
| A　初始记忆库 | 86.01 | 94.35 | 97.46 | 92.61 |
| B　随机追加 | 86.29 | 94.19 | 97.63 | 92.70 |
| C　按距离选取，直接追加 | 94.54 | 95.99 | 98.84 | 96.46 |
| D　按距离选取，验证后决定是否追加 | 93.70 | 95.05 | 98.45 | 95.73 |
| E　每轮全量重建 | 97.44 | 96.03 | 99.29 | 97.59 |

在相同的更新预算下，按距离选取特征比随机追加平均高出 3.75 个百分点。但加入验收和回退后，三个类别的测试成绩都低于直接追加。

Screw 第三轮可以看出原因。C、D 两组前两轮保留的记忆库相同，第三轮选出的 100 个特征也相同。加入这些特征后，验证 AUROC 从 94.84% 降到 94.80%，D 组因此拒绝更新。C 组保留了这批特征，独立测试 AUROC 却从 91.88% 升到 92.41%。这一次，验证集和测试集给出了相反的判断。

全量重建的测试成绩最高。五轮结束后，E 组三个记忆库共存储 50,959 个特征，D 组为 13,421 个，少了 73.66%。

[各组原始结果](reference/results.csv) · [Screw C 组逐轮分数](reference/screw_C.csv) · [D 组验收记录](reference/screw_D.csv) · [D 组独立测试](reference/screw_D_holdout.csv)

## 复现

以下命令在仓库根目录执行。只想核对已有结果时，运行 `python verify.py` 即可。它用 Python 标准库检查数据划分、验收记录和参考结果，无需 GPU 或原始图像。

### 环境

实验使用 Ubuntu 20.04、Python 3.10 和 RTX 4090。特征提取使用 GPU，最近邻检索使用 CPU 版 FAISS。首次运行需要下载 WideResNet-50-2 的 ImageNet V1 权重。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

### 数据

从 [MVTec AD 官网](https://www.mvtec.com/company/research/datasets/mvtec-ad) 下载原版数据集。将 `DATA` 指向直接包含 `screw/`、`pill/` 和 `cable/` 的目录，保留原始文件名和目录结构。

```bash
DATA=/path/to/mvtec_anomaly_detection
python run.py --data "$DATA" --check-only
```

随机种子为 42。打乱正常训练图像后，首尾各取 20%（向下取整）用于初始建库和正常验证，中间部分分成五批。批次顺序不代表真实生产时间。具体文件清单见 [splits/](splits/)。

| 类别 | 初始建库 | 增量反馈 | 验证集（正常 / 异常） | 测试集（正常 / 异常） |
|---|---:|---:|---:|---:|
| Screw | 64 | 192 | 64 / 40 | 41 / 79 |
| Pill | 53 | 161 | 53 / 47 | 26 / 94 |
| Cable | 44 | 136 | 44 / 31 | 58 / 61 |

**与官方测试协议的区别**：按缺陷类型分层抽取约三分之一的真实异常图像用于验证，其余异常图像和官方正常测试图像组成独立测试集。测试分数不参与选点和验收，表中结果不宜直接与使用官方完整测试集的论文数值比较。

### 运行与核对

复现三个类别的全部 15 组实验：

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --data "$DATA" --out outputs/all42
python verify.py --out outputs/all42
```

只跑 Screw 时可用下面的命令。每次运行需指定尚不存在的输出目录。校验依赖 Python 断言，请勿使用 `python -O`。

```bash
CUDA_VISIBLE_DEVICES=0 python run.py --data "$DATA" --category screw --out outputs/screw42
python verify.py --out outputs/screw42
```

以 `outputs/all42/screw/` 为例：

- `comparison/summary.csv` 记录五组最终结果。AUROC 取值为 0～1，`test_gain_pp` 为相对 A 组的增益，单位为百分点。
- `D/iteration_log.csv` 记录候选库和保留库的验证分数、验收决策及容量。第 0 轮为初始状态。
- `D/round_1/selected.csv` 记录第一轮选中的图像、位置和距离。其余轮次在对应目录中。
- `comparison/rounds.csv` 记录 C、D 两组各轮保留版本的验证与测试分数。`validation.csv` 和 `holdout.csv` 保存五组末轮逐图分数。

已在原实验环境中从头复现全部 15 组实验。各组验证与测试 AUROC、逐图分数和最终记忆库索引均与原记录一致。若换环境后结果有差异，可先检查初始建库分数，再对照逐轮日志定位首次出现差异的轮次。

## PatchCore 实现

采用 [Amazon PatchCore](https://github.com/amazon-science/patchcore-inspection) 的实现。图像短边缩放至 256，中心裁剪为 224 × 224。融合 layer2 和 layer3 后，每张图得到 784 个 1024 维特征。初始建库和全量重建均采用 10% 近似贪心核心集采样。图像分数取所有局部特征到最近邻的平方欧氏距离最大值。


- Roth et al. [Towards Total Recall in Industrial Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf). CVPR 2022.
- Bergmann et al. [MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf). CVPR 2019.
