# 基于深度学习的A股趋势预测与模拟交易系统

> Deep Learning-Based A-Share Stock Trend Prediction & Simulated Trading System

深度学习基础课程大作业 —— 使用 LSTM 和 Transformer 模型对A股市场进行收益率预测，并构建模拟交易回测系统。

---

## 📊 项目概览 / Overview

本项目实现了一套完整的**量化选股流水线**，覆盖从原始数据处理、特征工程、深度学习建模、模型评估到模拟交易回测的全流程。支持两种主流时间序列模型：**LSTM**（双向残差）和 **Transformer**（Encoder with CLS Token）。

核心思路：将股票预测建模为**截面排序问题**——模型学习的是未来 N 日收益率在横截面上的相对排名，而非绝对涨跌。

### 主要特点

- 🔄 **完整流水线**: 数据预处理 → 滑窗数据集构建 → 模型训练 → 评估 → 回测，一键运行
- 🤖 **双模型支持**: 增强版双向残差 LSTM 和 Transformer Encoder，可灵活切换
- 🎯 **多任务学习**: 同时优化 MSE（回归）、Pearson 相关系数（IC 最大化）和方向分类损失
- 🛡️ **防数据泄露**: 每个滑窗独立 Z-score 标准化，标签逐日截面归一化
- 📈 **真实回测**: 模拟 T+1 制度、佣金、滑点、印花税、100股整数手约束
- 🧠 **注意力池化**: LSTM 使用多头注意力聚合时间步信息，Transformer 使用可学习 CLS Token

---

## 📁 项目结构 / Project Structure

```
Stock_prediction/
├── code/                           # 源代码
│   ├── main.py                     # 入口文件，CLI 流水线编排
│   ├── config.py                   # 全局配置（路径、超参、策略参数）
│   ├── data_loader.py              # 数据加载、股票筛选、合并
│   ├── features.py                 # 技术指标特征工程
│   ├── dataset.py                  # 滑窗数据集构建
│   ├── model.py                    # LSTM + Transformer 模型定义
│   ├── train.py                    # 训练循环、早停、学习率调度
│   ├── evaluate.py                 # IC/ICIR/方向准确率/分位数收益
│   ├── backtest.py                 # 模拟交易回测引擎
│   ├── filter_stocks.py            # 预测结果过滤（ST、板块等）
│   ├── generate_orders.py          # 实盘下单指令生成
│   ├── fix_chinese.py              # matplotlib 中文显示修复
│   └── check_st.py                 # ST 股票加载测试
│
├── data/
│   ├── A股数据/                     # 原始数据（约 13,800+ 文件）
│   │   ├── basic.csv               # 股票基本信息（5,529 只）
│   │   ├── trade_cal.csv           # 交易日历
│   │   ├── daily/                  # 日线行情 (2535 天)
│   │   ├── market/                 # 指数行情（上证、沪深300、创业板）
│   │   ├── metric/                 # 基本面指标（PE/PB/市值等）
│   │   ├── moneyflow/              # 资金流向数据
│   │   ├── news/                   # 新闻头条
│   │   └── stock_st/               # ST 风险警示股票列表
│   └── processed/                  # 缓存中间数据
│
├── model/
│   ├── lstm/best_model.pth         # 训练好的 LSTM 模型 (~369 MB)
│   └── transformer/best_model.pth  # 训练好的 Transformer 模型 (~158 MB)
│
├── picture/
│   ├── lstm/                       # LSTM 训练曲线、回测图、预测结果
│   └── transformer/                # Transformer 训练曲线、回测图、预测结果
│
├── lstm_training_result.out        # LSTM 完整训练日志 (A100)
├── transformer_training_result.out # Transformer 完整训练日志 (A100)
├── requirements.txt                # Python 依赖
└── README.md                       # 本文件
```

---

## 🔧 安装 / Installation

### 环境要求

- Python ≥ 3.9
- PyTorch ≥ 2.0.0（推荐 CUDA 版本以启用 GPU 加速）
- 操作系统：Windows / Linux / macOS

### 安装步骤

```bash
# 1. 克隆仓库
git clone <repo-url>
cd Stock_prediction

# 2. 创建虚拟环境（推荐）
conda create -n stock python=3.10
conda activate stock

# 3. 安装依赖
pip install -r requirements.txt
```

### 依赖列表

| 包名 | 版本要求 | 用途 |
|------|---------|------|
| `torch` | ≥ 2.0.0 | 深度学习框架 |
| `pandas` | ≥ 1.5.0 | 数据处理 |
| `numpy` | ≥ 1.24.0 | 数值计算 |
| `scipy` | ≥ 1.10.0 | 统计检验 |
| `matplotlib` | ≥ 3.7.0 | 可视化（需要中文字体支持） |
| `scikit-learn` | ≥ 1.2.0 | 标准化工具 |
| `tqdm` | ≥ 4.65.0 | 进度条 |

### 中文字体配置

如果在绘图时出现中文方块乱码，运行：

```bash
python code/fix_chinese.py
```

---

## 🚀 快速开始 / Quick Start

### 运行完整流水线

```bash
# 默认使用 Transformer 模型
python code/main.py

# 或显式指定
python code/main.py --full --model transformer
```

### 分步执行

```bash
# 仅数据预处理
python code/main.py --preprocess

# 仅训练模型
python code/main.py --train --model lstm

# 仅评估模型
python code/main.py --evaluate --model lstm

# 仅回测
python code/main.py --backtest --model transformer

# 使用最新数据预测（生成选股列表）
python code/main.py --predict --model transformer
```

### 生成交易指令

```bash
python code/generate_orders.py
```

---

## ⚙️ 配置说明 / Configuration

所有配置集中在 `code/config.py` 中，主要包括：

### 数据配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MAX_STOCKS` | 300 | 股票池最大数量（按代码排序取前 N 只） |
| `EXCLUDE_ST` | True | 排除 ST（风险警示）股票 |
| `EXCLUDE_SUSPENDED` | True | 排除停牌股票 |
| `EXCLUDE_MARKETS` | ["北交所"] | 排除的市场板块 |

### 时间配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TRAIN_START` | 2017-01-01 | 训练集起始日期 |
| `TRAIN_END` | 2025-04-30 | 训练集结束日期 |
| `VAL_START` | 2025-05-01 | 验证集起始日期 |
| `VAL_END` | 2026-04-30 | 验证集结束日期 |

### 模型超参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MODEL_TYPE` | "transformer" | 模型类型：`"lstm"` 或 `"transformer"` |
| `SEQ_LEN` | 30 | 回看窗口长度（交易日） |
| `PRED_LEN` | 5 | 预测未来 N 日收益率 |
| `HIDDEN_DIM` | 512 | 隐藏层维度 |
| `NUM_LAYERS` | 4 | 网络层数 |
| `DROPOUT` | 0.2 | Dropout 比率 |
| `NUM_HEADS` | 8 | Transformer 多头注意力头数 |
| `BIDIRECTIONAL` | True | LSTM 是否双向 |

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `BATCH_SIZE` | 1024 | 批次大小 |
| `LEARNING_RATE` | 3e-4 | 初始学习率 |
| `EPOCHS` | 100 | 最大训练轮数 |
| `PATIENCE` | 20 | 早停耐心值 |
| `CORRELATION_LOSS_WEIGHT` | 0.3 | Pearson 相关损失权重 |
| `DIRECTION_LOSS_WEIGHT` | 0.1 | 方向分类损失权重 |

### 交易策略参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `TOP_N` | 30 | 持仓股票数量 |
| `TOP_K` | 3 | 每日调仓数量 |
| `INITIAL_CAPITAL` | 1,000,000 | 初始资金（元） |
| `COMMISSION_RATE` | 0.0003 | 佣金费率（万三） |
| `SLIPPAGE` | 0.001 | 滑点（0.1%） |
| `STAMP_TAX` | 0.001 | 印花税（卖出单边 0.1%） |

---

## 🧠 模型架构 / Model Architecture

### LSTM 模型

```
输入 (30天 × 54特征)
  ↓
输入投影: Linear → LayerNorm → GELU → Dropout
  ↓
4层 双向残差 LSTM (Hidden=512, 每层双向拼接后 1024 维)
  ├── 层间残差连接 + LayerNorm + Dropout
  ↓
多头注意力查询池化 (MultiheadAttention + 可学习 Query Token)
  ↓
共享特征 (1024 维)
  ├──→ MLP 回归头: 1024→512→256→128→1（预测收益率）
  └──→ 方向分类头: 1024→128→1（预测涨跌）
```

### Transformer 模型

```
输入 (30天 × 54特征)
  ↓
输入投影: Linear → LayerNorm → GELU → Dropout
  ↓
[CLS] Token 拼接 + 正弦位置编码
  ↓
4层 Transformer Encoder (d_model=512, d_ff=2048, heads=8, GELU)
  ↓
提取 [CLS] Token 隐状态 (512 维)
  ├──→ MLP 回归头: 1024→512→256→128→1
  └──→ 方向分类头: 1024→128→1
```

---

## 📈 模型性能 / Model Performance

训练环境：**NVIDIA A100-SXM4-80GB**，PyTorch 2.12.0

验证集：2025-05-01 至 2026-04-30（约 155 个交易日）

### 评估指标

| 指标 | LSTM | Transformer | 说明 |
|------|------|-------------|------|
| **IC 均值** | 0.0882 | **0.0948** | Spearman 日度秩相关系数均值 |
| **IC 标准差** | 0.0788 | 0.0920 | IC 波动性 |
| **ICIR** | **1.1184** | 1.0311 | IC 信息比率 (IC Mean / IC Std) |
| **IC > 0 比率** | **88.39%** | 81.29% | IC 为正的交易日占比 |
| **方向准确率** | 52.47% | **53.99%** | 预测涨跌方向正确率 |
| **排序准确率** | 71.61% | **72.26%** | Top 30% 股票跑赢 Bottom 30% 概率 |

### 回测表现（考虑交易成本）

| 指标 | LSTM | Transformer |
|------|------|-------------|
| **总收益率** | +22.64% | **+25.85%** |
| **年化收益率** | 41.30% | **47.10%** |
| **年化波动率** | 15.69% | **14.56%** |
| **夏普比率** | 2.21 | **2.65** |
| **最大回撤** | **-5.55%** | -6.97% |
| **日胜率** | 61.04% | **63.64%** |

---

## 🔬 流水线详解 / Pipeline Details

### 1. 数据预处理 (`data_loader.py`)

- 加载 `basic.csv` 获取股票基本信息（代码、名称、行业、上市日期）
- 股票池筛选：排除 ST → 排除指定板块（北交所）→ 排除训练开始后上市的股票 → 按代码排序取前 300 只
- 按交易日历逐一加载 `daily/*.csv`，合并为统一 DataFrame
- 可选加载基本面指标 (`metric/`) 和资金流向 (`moneyflow/`)
- 缓存至 `data/processed/merged_data.pkl`

### 2. 特征工程 (`features.py`)

对每只股票独立计算（使用 `groupby` 防止跨股票泄露）：

| 类别 | 指标 |
|------|------|
| 收益率 | 1日收益率、对数收益率、日内收益、隔夜收益、高低价差、上下影线 |
| 移动均线 | MA5/10/20/60、收盘价与均线比率、均线交叉比率 |
| MACD | DIF、DEA、柱状图、MACD/收盘价比率 |
| RSI | 6/14/24 日 RSI（Wilder 平滑） |
| 布林带 | %B、带宽 |
| ATR | 平均真实波幅（EMA 平滑） |
| 成交量 | 成交量比率、成交额比率、量价相关性 |
| 动量 | 3/5/10/20 日多周期收益率和波动率 |

### 3. 数据集构建 (`dataset.py`)

- 标签：未来 N 日收益率 = `close_{t+N} / close_t - 1`
- 截面归一化：每个交易日内，所有股票的标签进行 Z-score 标准化，使模型学习相对排序
- 滑窗构建：对每只股票创建 `(30, n_features)` 的窗口，每个窗口独立 Z-score 标准化
- 时间序列划分：按日期切分训练集/验证集（不随机打乱，防止未来信息泄露）
- 训练时返回 `(X, y_reg, y_dir)` 三元组以支持多任务学习

### 4. 模型训练 (`train.py`)

- **损失函数**：`Total Loss = MSE + λ_corr × (1 - Pearson r) + λ_dir × BCE`
- **学习率调度**：前 5 个 epoch 线性预热 → 余弦退火重启（CosineAnnealingWarmRestarts）
- **动态权重**：相关性损失和方向损失权重前 10 个 epoch 线性预热
- **早停机制**：
  - 验证损失早停（patience=20）：验证损失不再下降
  - 过拟合检测（patience=10）：训练损失下降但验证损失上升
- **梯度裁剪**：最大梯度范数 1.0
- **正则化**：Dropout (0.2)、Weight Decay、LayerNorm

### 5. 模型评估 (`evaluate.py`)

- **IC (Information Coefficient)**：每日预测分数与真实收益的 Spearman 秩相关系数
- **ICIR**：IC 均值 / IC 标准差，衡量预测稳定性
- **方向准确率**：预测方向与实际涨跌一致的比例
- **排序准确率**：得分 Top 30% 的股票是否跑赢 Bottom 30%
- **分位数收益**：将股票按得分分 5 组，检验收益单调性

### 6. 模拟回测 (`backtest.py`)

模拟真实 A 股交易环境：

- **T+1 制度**：当日买入次日才能卖出
- **交易成本**：佣金 0.03%（双边）、滑点 0.1%、印花税 0.1%（卖出单边）
- **整数手约束**：A 股以 100 股（1 手）为最小交易单位
- **调仓规则**：
  - 首日：等权买入得分最高的 30 只股票
  - 每日：卖出持仓中得分最低的 3 只 → 买入未持仓中得分最高的 3 只
- **基准对比**：与上证指数、沪深 300、创业板指对比

### 7. 预测输出

- 使用最新数据对所有股票打分
- 输出 Top-N 推荐股票列表
- `generate_orders.py` 基于市值 Softmax 分配资金，生成 100 股整数手交易指令

---

## 📝 代码规范

本项目遵循以下编码原则，确保代码质量和可维护性：

- **模块化设计**：每个模块职责单一，通过 `config.py` 统一配置
- **防数据泄露**：所有标准化操作在样本维度独立完成，不使用未来信息
- **可复现性**：固定随机种子，股票按代码排序确保结果一致
- **类型提示**：关键函数使用 Python type hints
- **缓存机制**：预处理数据自动缓存，避免重复计算


## 📄 许可

本项目仅用于学术研究和教育目的。**不构成任何投资建议**。股市有风险，投资需谨慎。

---

> 🎓 深度学习基础课程大作业 | 2026
