# CIFAR-10 图像分类对照实验

项目用 MLP、CNN 和 ResNet18 完成实验 4-1 至 4-6。实验重点是控制变量、比较训练与验证表现，以及解释曲线和训练预算。各组共用同一份分层验证划分。同名配置在一次运行中只训练一次。

## 项目结构

| 文件 | 用途 |
| --- | --- |
| `train.py` | 组织数据划分、训练、绘图和可选的独立测试 |
| `config.py` | 实验配置、CSV 字段和命令行参数 |
| `dataset.py` | 数据变换、分层抽样、加载器和离线冒烟数据 |
| `models.py` | MLP、CNN 和 ResNet18 |
| `trainer.py` | 训练、干净训练集评估、验证、权重保存和 Batch 记录 |
| `visualize.py` | 从 CSV、JSON 生成六张基础图、四张分析图和一张汇总图 |
| `utils.py` | 随机种子、JSON 和权重保存 |
| `requirements.txt` | 运行依赖 |
| `CHANGELOG_AND_TESTS.md` | 修改说明、测试命令和实测结果 |
| `tests/test_results.py` | CPU 回归测试，覆盖非有限损失、残缺记录及比较口径 |

## 安装与运行

在解压后的项目目录中安装依赖。推荐使用独立的 Python 虚拟环境。

### GPU 环境安装（CUDA 版 PyTorch）

`requirements.txt` 中的 `torch` 不带版本约束，直接 `pip install -r requirements.txt` 装到的是 **CPU 版**（Windows 上 PyPI 的默认 wheel 为 CPU-only），此时 `--device cuda` 会报 `CUDA device requested but unavailable`。要用 GPU 必须显式指定 CUDA 构建：

```bash
# 1) 先确认驱动支持的最高 CUDA 版本（nvidia-smi 右上角的 CUDA Version）
nvidia-smi

# 2) 安装 CUDA 版 PyTorch，必须成对安装且版本匹配
python -m pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.14.1+cu126" "torchvision==0.29.1+cu126"

# 3) 验证，必须输出 True
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

版本选择依据：

- torch 2.15.0 目前**只有 CPU wheel**，CUDA 索引中最高分别为 `cu126 → 2.14.1`、`cu128 → 2.11.0`、`cu130 → 2.14.1`，因此 GPU 运行需退到 2.14.1；
- `cu126` 属 CUDA 12.x，可在 12.x 驱动上运行（如驱动 566.24 → CUDA 12.7）；`cu130` 需要 580+ 驱动，驱动不足时装上也用不了；
- CUDA wheel 已自带 cudart/cuBLAS/cuDNN，**无需**另装 CUDA Toolkit；只有编译自定义 CUDA 算子时才需要 `nvcc` 与 MSVC；
- `torch` 与 `torchvision` 必须同为 cu126 或同为 CPU 版，混装会报 `operator torchvision::nms does not exist`。

其余依赖：

```bash
python -m pip install -r requirements.txt
```

```bash
# 离线冒烟，不需要 CIFAR-10 或 ResNet18 权重
python train.py --synthetic --experiment 4-1 --train-per-class 20 --epochs 2 --out smoke_test

# 正式运行单组实验
python train.py --experiment 4-1 --download --out results_4_1

# 运行全部六组，并用各配置的最优权重评估独立测试集
python train.py --experiment all --download --test --out results_all

# 单独运行学习率对比并调整移动平均窗口
python train.py --experiment 4-4 --download --moving-average-window 30 --out results_4_4

# 选择 GPU，并从本地读取官方 ResNet18 ImageNet 权重
python train.py --experiment all --device cuda --download --test --weights-file /path/to/resnet18-f37072fd.pth --out results_gpu
```

`--download` 控制 CIFAR-10 数据下载。4-3 和全组运行需要 4-3 的官方 ResNet18 ImageNet 权重。未指定 `--weights-file` 时，torchvision 会先查找缓存，必要时尝试下载，即使使用 `--synthetic` 也如此。每次运行的 `--out` 必须尚不存在。

`--target-accuracy` 使用 0 到 100 之间的百分数，默认 60。`--moving-average-window` 使用正整数，默认 20 次更新。两者只影响绘图。用 `python train.py --help` 可查看所有参数。

运行离线回归测试可用 `python -m unittest discover -s tests -v`。

### 从既有结果重新绘图

```bash
python visualize.py --results results_all --out replotted --target-accuracy 65 --moving-average-window 10
```

新图保存在 `replotted/figures/`。省略绘图参数时沿用源目录的配置，旧配置缺省时使用 60 和 20。此命令只读取原有 CSV、JSON，不载入数据集或模型权重。历史结果缺少 `batch_metrics.csv` 时，终端和 4-4 分析图会明确指出缺失，已有逐轮图照常生成。若缺少实验清单，程序用已运行配置识别能组成完整对照的组。

## 结果文件

| 路径 | 内容 |
| --- | --- |
| `config.json` | 参数、环境、所选组及计划配置 |
| `split.json` | 保留与实际评估的验证索引，以及各训练规模的索引 |
| `summary.json` | 所有已启动配置的状态和汇总指标 |
| `<配置>/metrics.csv` | 每轮损失、准确率和累计优化器更新次数 `steps` |
| `<配置>/summary.json` | 样本数量 `n_train`、已完成轮数、累计成功更新次数 `steps_completed`、最优与最后一轮指标等 |
| `<配置>/best.pt` | 验证准确率最高的权重。并列时保留最早轮次，至少完成一次有效验证才会生成 |
| `<配置>/batch_metrics.csv` | 仅当运行范围包含 4-4 时，给 `cnn_lr_low`、`cnn` 和 `cnn_lr_high` 写入 |
| `figures/*.png` | 300 DPI 图片。全组六张基础图、四张分析图和一张汇总图。单组输出两张或三张 |

`metrics.csv` 中，`train_opt_loss` 是优化过程中记录的、按样本加权的训练损失。图中的 `train_loss` 与 `train_acc` 来自每轮训练后用 `clean_loader` 在同一批训练索引上做的评估。这一步使用未随机增强的图像。有增强的配置也采用这个口径。准确率以 0 到 100 的百分数存储。

`batch_metrics.csv` 包含 `epoch`、`batch`、`global_step`、`batch_loss` 和 `updated`。`epoch`、`batch` 从 1 开始。每次成功更新写入 `updated=1`，且 `global_step` 累加 1。训练 Batch 出现 NaN 或 Inf 时保留原始值，写入 `updated=0`，该行的 `global_step` 是异常发生时已完成的更新数，未发生更新时为 0。验证或训练集评估异常记入配置状态与错误信息。提前终止时，已完成的逐轮记录及异常前已成功完成的 Batch 更新仍可用于绘图。

启用 `--test` 后，已完成配置使用 `best.pt` 评估独立测试集，结果追加到 JSON。汇总图使用 `best_val_acc` 和 `best_epoch`，最终一轮验证准确率另存为 `last_val_acc`，独立测试准确率另存为 `test_acc`。

## 图片与解读

| 实验 | 基础图 | 针对性图及读法 |
| --- | --- | --- |
| 4-1 | `curves_4-1.png` | 比较 MLP 和 CNN 的学习曲线，观察空间局部结构与分类表现的关系。两种模型的参数与结构也有差异 |
| 4-2 | `curves_4-2.png` | 比较 CNN 与随机初始化 ResNet18，结合训练和验证曲线判断学习表现 |
| 4-3 | `curves_4-3.png` | `convergence_4-3.png` 比较验证准确率、首次达到目标的记录轮次以及最优点。未达到时显示 `Not reached` |
| 4-4 | `curves_4-4.png` | `optimization_4-4.png` 同时展示逐 Batch 原始损失和后向移动平均，比较 0.0001、0.001、0.01 三种学习率。异常用 × 标出，缺失处断线 |
| 4-5 | `curves_4-5.png` | `generalization_4-5.png` 保留有符号泛化差距，单位为百分点，即 `train_acc - val_acc`。柱图显示各配置最终记录轮次，轮数不同会标明。泛化差距缩小后仍需看验证准确率和损失 |
| 4-6 | `curves_4-6.png` | `data_scale_4-6.png` 使用可用配置共同拥有有效指标的最后一轮，按真实训练样本数比例绘制准确率和差距，同时显示比较轮次的累计更新次数 |
| 总览 | `summary_accuracy.png` | 按固定配置顺序展示已运行项目的最优验证准确率及轮次，高亮公共 CNN。缺失指标显示为文字，提前结束时保留有效结果并标记状态 |

所有基础图左侧为交叉熵损失，右侧为准确率。同一配置的训练与验证使用相同颜色，训练虚线、验证实线，星标为验证准确率最高的记录。数据规模图的点和柱分别沿用各配置颜色，两条折线连接不同规模在共同轮次的记录。移动平均使用当前更新和此前连续有效更新，开头按已积累的记录计算，遇到缺失或非有限值时重置窗口。原始曲线和逐轮数据保持原有取样点。

### 控制变量

- 默认每类训练 1,000 张、保留验证集每类 500 张，训练 10 轮，Batch Size 为 128。4-6 默认使用 2,000、5,000 和 10,000 张训练图像，分别取每类训练池相同起点的前 1/5、1/2 和全部。绘图读取真实计数，调整训练规模后会同步改变横坐标。
- 固定 Epoch 时，样本多的配置通常做更多优化器更新。4-6 在共同轮次比较，样本规模与更新预算仍可能同时影响结果。曲线分析时应报告两者。
- 4-3 的两个 ResNet18 采用同一结构，4-2 使用随机初始化的 ResNet18。汇总图可定位配置和最高验证点，实验结论以各组的受控对照为依据。
- `--synthetic` 用于流程验收。模拟数据的曲线不代表 CIFAR-10 分类表现。
