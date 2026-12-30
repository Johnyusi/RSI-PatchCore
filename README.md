# RSI-PatchCore

《深度学习》课程技术报告 **面向工业异常检测的反馈驱动记忆库递归自我改进研究** 的实验代码。

以冻结的 WideResNet-50-2 提取局部特征。对已确认合格的新增图像，优先补充与现有记忆库距离较远的特征。每轮更新后的记忆库既用于检测，又用于下一轮距离计算。模型参数、选点规则与验收阈值固定。

## 1. 无需 GPU，先核对已有结果

在项目根目录运行，Python 3.10，无需安装第三方包：

```bash
python verify.py
```

该命令核对三类样本清单的互斥性、逐轮验收决策、容量和末轮验证结果，汇总已保存的独立测试结果。它不执行模型推理。所有脚本均须保留 Python 断言，请勿使用 -O。

| 报告组别 | 方法 | 三类平均测试 AUROC | 三类特征总数 |
|---|---|---:|---:|
| A | 静态初始库 | 92.61% | 12621 |
| B | 随机追加 | 92.70% | 14121 |
| C | 按当前库距离选点，直接追加 | 96.46% | 14121 |
| D | 按当前保留库选点，验收后更新 | 95.73% | 13421 |
| E | 每轮对全部已到达的正常样本重建 10% 核心集 | 97.59% | 50959 |

本仓库采用最终报告的五组编号。原始六组实验中的静态反馈 E 未纳入此版，原 F（全量重建）在此处为 E。各类独立建库，按第 5 轮实际保留状态比较，AUROC 三类等权平均。D 相对 A 提高 3.12 个百分点，相对 C 低 0.72 个百分点。D 比全量重建的向量总数少 73.66%，未测量实际加速比。

## 2. 准备环境与数据

原实验使用 Ubuntu 20.04、Python 3.10、RTX 4090、PyTorch 2.1.2+cu121、Torchvision 0.16.2+cu121 和 CPU FAISS。需要支持 CUDA 12.1 的 NVIDIA 驱动。首次加载将下载 ImageNet V1 权重，离线运行前请将对应权重放入 PyTorch 缓存。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

从 [MVTec AD 官网](https://www.mvtec.com/company/research/datasets/mvtec-ad) 获取原版 MVTec AD，遵守其使用条款。根目录应直接包含 screw、pill、cable，保留 PNG 文件名及缺陷类型目录。无需复制图像到仓库。

```text
mvtec_anomaly_detection/
├── screw/
│   ├── train/good/*.png
│   └── test/{good,各缺陷类型}/*.png
├── pill/    （同上）
└── cable/   （同上）
```

## 3. 复现实验

将 DATA 改为数据根目录。以下命令分别检查数据、运行 Screw、运行三类并与参考结果比较。单类和全部实验可任选其一。每次使用一个尚不存在的输出目录，以免覆盖已有结果。

```bash
DATA=/path/to/mvtec_anomaly_detection
python run.py --data "$DATA" --check-only
CUDA_VISIBLE_DEVICES=0 python run.py --data "$DATA" --category screw --out outputs/screw42
python verify.py --out outputs/screw42

CUDA_VISIBLE_DEVICES=0 python run.py --data "$DATA" --out outputs/all42
python verify.py --out outputs/all42
```

检查单一类别时也可给 --check-only 加 --category screw。脚本在不同进程中顺序执行以下阶段。

| 文件 | 工作 |
|---|---|
| src/initialize.py | 重建并核对 seed 42 划分，提取特征，构建初始核心集 |
| src/controller.py | D 组五轮选点、候选评价、回退和快照重载核对 |
| src/build.py | 独立构建 B、C 和 E 各轮快照 |
| src/score.py | 完成更新后评价五组末轮及 C、D 各轮保留库 |

输入图像缩放至短边 256，中心裁剪 224。使用 layer2、layer3，每图 784 个 1024 维特征，近似贪心采样 10%。FAISS 精确 1-NN 使用平方欧氏距离，图像分数取局部最大值。

### 数据与验收协议

将正常训练图像打乱，首尾各取总数的 20%（向下取整）用于初始化和正常验证，余下均分五批。按缺陷类型分层抽取约三分之一异常图像用于验证。其余异常图和官方正常测试图组成独立测试集。与官方完整测试集协议不同，真实异常标签参与验收。随机批次不表示真实时间顺序。

| 类别 | 初始 | 反馈 | 验证正常/异常 | 测试正常/异常 | D 接受轮次 |
|---|---:|---:|---:|---:|---|
| Screw | 64 | 192 | 64/40 | 41/79 | 1、2、4 |
| Pill | 53 | 161 | 53/47 | 26/94 | 1、2、4、5 |
| Cable | 44 | 136 | 44/31 | 58/61 | 1 |

B、C、D 每轮选 100 个位置，每图最多 10 个。D 仅在验证 AUROC 的未舍入增量严格大于 0.001 时接受，拒绝后保持原库并处理下一批。测试分数不参与选点或验收。如需修改协议，须同步调整对照清单及校验逻辑。

### 输出与核验

以 outputs/all42/screw/ 为例：

- D/iteration_log.csv 给出候选和保留 AUROC、决策、容量及耗时。round_0 为初始状态。D/round_1 至 round_5 含选点、候选向量、逐图验证分数与保留索引。
- comparison/summary.csv 给出五组末轮结果，validation.csv 和 holdout.csv 保存逐图分数。comparison/rounds.csv 给出 C、D 各轮保留版本的验证和独立测试表现。被拒绝候选的独立测试分数不在此表。
- splits/ 保存原始相对路径清单。reference/ 保存 15 组汇总、三个类别 D 组决策日志以及 Screw C、D 组逐轮实测记录。AUROC 以 0～1 记录，test_gain_pp 为百分点。
- verify.py --out 核对已运行类别的五组容量、验证和测试 AUROC，以及 D 组各轮结果。不同硬件、依赖或数值误差可能改变特征排序及后续决策。若检验失败，优先对比初始分数与首次分歧轮次。不要用独立测试结果调整阈值。

## 4. 来源与范围

- Roth 等，**Towards Total Recall in Industrial Anomaly Detection**，CVPR 2022。[论文](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)
- Bergmann 等，**MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection**，CVPR 2019。
- vendor/src/patchcore 为原实验使用的 [Amazon PatchCore](https://github.com/amazon-science/patchcore-inspection) 源码快照，来自 ZIP，提交号未核实。保留上游 Apache-2.0 LICENSE 与 NOTICE。该许可说明针对第三方部分。
- 实验控制脚本从原实验整理，统一了三类入口和组号，增加清单复核及逐轮回放。仓库不含数据、模型权重、原服务器配置或个人文档。仅加载自己生成且可信的索引与参数文件。
