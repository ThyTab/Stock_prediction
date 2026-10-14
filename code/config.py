"""
项目配置文件
-----------
集中管理所有路径、模型超参数、训练参数和交易策略参数。
修改配置只需改此文件，无需改动其他代码。
"""

import os

import matplotlib.pyplot as plt
# 设置中文字体，防止图片中文字显示为方框
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

import torch

# ============================================================
# 路径配置
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data", "A股数据")
DAILY_DIR = os.path.join(DATA_DIR, "daily")
METRIC_DIR = os.path.join(DATA_DIR, "metric")
MONEYFLOW_DIR = os.path.join(DATA_DIR, "moneyflow")
MARKET_DIR = os.path.join(DATA_DIR, "market")
NEWS_DIR = os.path.join(DATA_DIR, "news")
STOCK_ST_DIR = os.path.join(DATA_DIR, "stock_st")
INDEX_WEIGHT_DIR = os.path.join(DATA_DIR, "index_weight")
PROCESSED_DIR = os.path.join(PROJECT_DIR, "data", "processed")   # 用于保存预处理后的数据

# 确保关键目录存在
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ============================================================
# 股票池配置
# ============================================================
EXCLUDE_ST = True               # 排除 ST 股票
EXCLUDE_SUSPENDED = True        # 排除当日停牌股票
EXCLUDE_MARKETS = ["北交所"]     # 排除的市场类型
MAX_STOCKS = 300                # 最多使用的股票数 (None = 全量，按市值排序取前N)
STOCK_POOL_BENCHMARK = "000300.SH"  # 如果使用指数成分股作为股票池，设为指数代码；None 则全市场选股

# ============================================================
# 时间范围
# ============================================================
TRAIN_START = "2017-01-01"
TRAIN_END = "2025-04-30"
VAL_START = "2025-05-01"
VAL_END = "2026-04-30"

# ============================================================
# 模型配置
# ============================================================
MODEL_TYPE = "transformer"             # 模型类型: "lstm" | "transformer"
SEQ_LEN = 30                    # 回看窗口长度（交易日数）

# 模型相关的输出目录 (依赖 MODEL_TYPE, 须在此定义)
MODEL_DIR = os.path.join(PROJECT_DIR, "model", MODEL_TYPE)
PICTURE_DIR = os.path.join(PROJECT_DIR, "picture", MODEL_TYPE)
for _d in [MODEL_DIR, PICTURE_DIR]:
    os.makedirs(_d, exist_ok=True)
PRED_LEN = 5                    # 预测未来 N 日收益率 (5日比1日信号更稳定)
HIDDEN_DIM = 512                # 隐藏层维度 (RTX 5090 可支撑更大模型)
NUM_LAYERS = 4                  # LSTM / Transformer 层数
DROPOUT = 0.2                   # Dropout 比率
BIDIRECTIONAL = True            # LSTM 是否双向 (Transformer 忽略)
NUM_HEADS = 8                   # Transformer 注意力头数 (LSTM 忽略)

# ============================================================
# 训练配置
# ============================================================
BATCH_SIZE = 1024
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
EPOCHS = 100
PATIENCE = 20                   # 早停：验证损失不下降的容忍轮数
OVERFIT_PATIENCE = 10           # 过拟合容忍轮数
GRAD_CLIP = 1.0                 # 梯度裁剪阈值
USE_SCHEDULER = True            # 是否使用学习率调度器
LR_REDUCE_FACTOR = 0.5          # 学习率衰减因子
LR_REDUCE_PATIENCE = 5          # 衰减耐心值
USE_COSINE_SCHEDULER = True     # 使用余弦退火热重启 (比 ReduceLROnPlateau 更好)
T_0 = 10                        # 余弦退火初始周期
T_MULT = 2                      # 每次重启周期倍数
MIN_LR = 1e-6                   # 最小学习率
CORRELATION_LOSS_WEIGHT = 0.3   # 相关性损失权重 (辅助优化 IC)
CORR_WARMUP_EPOCHS = 10         # 相关性损失预热轮数 (从 0 线性增长)
DIRECTION_LOSS_WEIGHT = 0.3     # 方向分类损失权重 (直接优化涨跌方向)
DIR_WARMUP_EPOCHS = 5           # 方向损失预热轮数
LR_WARMUP_EPOCHS = 5            # 学习率预热轮数 (Transformer 需要)

# ============================================================
# 交易策略配置（用于回测和模拟交易）
# ============================================================
TOP_N = 30                      # 持仓股票数量 (更大GPU可运行更多股票)
TOP_K = 3                       # 每日调仓数量（卖出最低 K 只，买入最高 K 只）
INITIAL_CAPITAL = 1_000_000     # 初始资金（元）
COMMISSION_RATE = 0.0003        # 手续费率（万三）
SLIPPAGE = 0.001                # 滑点（千一）
STAMP_TAX = 0.001               # 印花税（卖出千一，A股仅卖出收取）

# ============================================================
# 特征工程配置
# ============================================================
USE_TECHNICAL_INDICATORS = True  # 是否使用技术指标
USE_METRIC_DATA = False         # 是否使用基本面数据（需加载 metric/ 目录）
USE_MONEYFLOW_DATA = False      # 是否使用资金流向数据（需加载 moneyflow/ 目录）
MA_WINDOWS = [5, 10, 20, 60]    # 移动平均窗口
RSI_PERIODS = [6, 14, 24]       # RSI 计算周期
FEATURE_VERSION = 4             # 特征版本号 (修改特征工程后递增，自动触发数据集重建)

# ============================================================
# 其他
# ============================================================
RANDOM_SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_PARALLEL = True             # 是否使用多进程数据加载
NUM_WORKERS = 4                 # DataLoader 工作进程数

# 设置随机种子
import random
import numpy as np
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
