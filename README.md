# 赤潮异常值预测

这是一个基于Transformer架构的时序预测系统，结合强化学习进行超参数自动优化。系统支持单站点和多站点批量训练。

## 项目结构

```
.
├── data.py           # 数据加载和预处理模块
├── model.py          # Transformer模型定义
├── train.py          # 训练配置和训练循环
├── policy.py         # 强化学习策略模块（基于Diffusion）
├── pipeline.py       # 主要训练流程和批量处理
└── utils.py          # 工具函数
```

## 核心功能

### 1. 数据预处理

- 自动读取时序CSV文件，处理时间列和数值列
- 添加时间特征（月份、季节、小时等周期性编码）
- 计算滚动统计特征（均值、标准差）
- 数据标准化和训练/验证/测试集划分

### 2. Transformer模型

- 编码器-解码器架构，支持多步预测
- 位置编码和自注意力机制
- 教师强制训练和自回归推理
- 可配置的模型维度、头数、层数等

### 3. 强化学习超参数优化

- 基于Diffusion模型的策略网络
- REINFORCE算法进行策略梯度更新
- 自动搜索学习率、dropout、模型维度等超参数
- 多折交叉验证评估配置性能

### 4. 训练流程

- 监督学习预训练 + 强化学习微调
- 早停机制和学习率调度
- 时间序列交叉验证
- 模型保存和训练历史记录

## 代码讲解（模块速览）

### 整体流程

- 数据读取与特征构造在 `data.py` 和 `pipeline.py`，把时间序列转成滑动窗口样本。
- 模型结构在 `model.py`，是编码器-解码器的 `TimeSeriesTransformer`，支持多步预测。
- 训练与评估在 `train.py`，包含早停、学习率调度和指标计算。
- 超参数策略在 `policy.py`，用扩散式采样 + REINFORCE 优化配置。
- 训练入口与批量处理在 `pipeline.py`。

### 数据与样本构造

- `load_site_timeseries()` 读取 CSV，把 `dt_show` 转成时间索引，清洗数值列并去掉无效值。
- `SlidingWindowDataset` 把序列切成 `[t-L, t)` 预测 `[t, t+H)` 的样本，L 为 `lookback`，H 为 `horizon`。
- `add_time_features()` 添加周期性编码（月份/年内日/小时的 sin/cos）和滚动统计（24/168 窗口均值/标准差）。
- `prepare_dataset()` 做训练/验证/测试切分并标准化。

### 模型结构（Transformer）

- `PositionalEncoding` 为序列提供正弦位置编码。
- `TimeSeriesTransformer`：
	- 编码器处理历史窗口，提取上下文表征。
	- 解码器使用可学习的 `decoder_queries`，自回归生成未来 H 步。
	- 训练支持 teacher forcing，推理使用纯自回归。

### 训练与评估

- `TrainConfig` 定义训练超参。
- `train_one_config()` 负责训练循环、早停、指标计算（RMSE/MAE/CORR）。

### 强化学习超参优化

- `GaussianPolicy` 用 DDPM 风格反向扩散采样超参向量并映射到真实配置。
- `reinforce_step()` 用 REINFORCE 更新策略参数。

## 快速开始

### 安装依赖

```bash
pip install torch numpy pandas scikit-learn
```

### 单站点训练

```bash
ython pipeline.py --csv ./data_by_code/JX01.csv --out ./outputs72 --iters 4 --samples 6 --horizon 72 --val_folds 3
```

### 批量训练

```bash
python pipeline.py --data_dir ./data_directory --out ./batch_outputs --iters 4 --samples 6 --horizon 3 --val_folds 3
```

### 仅检查数据集

```bash
python pipeline.py --data_dir ./data_directory --scan_only
```

## 参数说明

- `--csv`: 单个CSV文件路径
- `--data_dir`: 批量模式的数据目录
- `--out`: 输出目录
- `--iters`: RL迭代次数（默认4）
- `--samples`: 每次迭代采样配置数（默认6）
- `--horizon`: 预测未来步数（默认3）
- `--val_folds`: 交叉验证折数（默认3）
- `--scan_only`: 仅检查数据集，不训练

## 数据格式要求

CSV文件应包含：

- `dt_show`列：时间戳，支持多种日期格式
- 目标变量列（默认 `yelvsu`）：要预测的数值
- 其他特征列：用于模型输入的特征

## 输出文件

训练完成后会生成：

- `best_model.pt`: 最佳模型权重
- `train_history.csv`: 训练历史记录
- `best_config.txt`: 最佳配置参数
- `metrics_summary.csv`: 验证集和测试集指标
- `batch_summary.csv`: 批量模式下的各站点汇总

## 核心配置参数

系统自动优化的超参数包括：

- `lookback`: 历史窗口长度
- `d_model`: 模型维度
- `lr`: 学习率
- `dropout`: 丢弃率
- `weight_decay`: 权重衰减
