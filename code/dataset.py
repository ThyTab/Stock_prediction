"""
滑动窗口数据集构建模块
---------------------
功能:
  1. 为每只股票构造预测标签 (未来 N 日收益率)
  2. 构建滑动窗口: 用过去 SEQ_LEN 天的特征预测未来 PRED_LEN 日收益率
  3. 逐窗口标准化 (关键: 每个窗口使用自身均值和标准差, 防止数据泄露)
  4. 按时间顺序划分训练集/验证集 (禁止随机打乱)
  5. 封装为 PyTorch Dataset 和 DataLoader
"""

import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from config import *
from features import get_feature_columns


def construct_labels(df, pred_len=PRED_LEN):
    """
    构造预测标签: 未来 N 日收益率。

    label = (close_{t+N} - close_t) / close_t

    对每只股票独立计算，使用 groupby + shift 确保不跨股票泄露。
    """
    df = df.copy()
    df = df.sort_values(["ts_code", "trade_date"])
    g = df.groupby("ts_code")

    # 未来 N 日收益率
    df["label"] = g["close"].transform(lambda x: x.shift(-pred_len) / x - 1)

    # 未来价格 (用于调试)
    df["future_close"] = g["close"].transform(lambda x: x.shift(-pred_len))

    # 标签的截面标准化 (在后续每个截面上做)
    df["label_raw"] = df["label"]

    # 只保留标签在未来存在的行
    df = df.dropna(subset=["label"]).reset_index(drop=True)

    print(f"[label] pred_len={pred_len}, 有效样本: {len(df):,}")
    return df


def cross_sectional_normalize_labels(df):
    """
    在每个交易日截面上，将标签 (未来收益率) 做 z-score 标准化。
    这样做可以消除市场整体涨跌的影响，让模型学习股票间的相对排序。
    操作在 dropna 之后进行，确保每个截面有足够的股票。
    """
    df = df.copy()
    g = df.groupby("trade_date")
    mean = g["label"].transform("mean")
    std = g["label"].transform("std")
    # ddof=1 可能导致单股票截面 std=NaN，用 1 替代避免 NaN
    std = std.fillna(1.0)
    df["label_cs"] = (df["label"] - mean) / (std + 1e-8)
    return df


def build_sliding_windows(df, stock_codes, feature_cols, seq_len=SEQ_LEN):
    """
    为每只股票构建滑动窗口样本。

    对每只股票:
      - 按时间排序
      - 对每个有效位置 t (t >= seq_len-1):
          X[t] = 特征[t-seq_len+1 : t+1]  (shape: seq_len x n_features)
          y[t] = df["label_cs"].iloc[t]

    关键约束 (防止数据泄露):
      - 窗口标准化: 每个窗口使用自身的均值和标准差做 z-score，
        不使用任何窗口外的信息。

    参数:
      df: 含特征和标签的 DataFrame
      stock_codes: 股票代码列表
      feature_cols: 使用的特征列名
      seq_len: 回看窗口长度

    返回:
      X: np.ndarray, shape (n_samples, seq_len, n_features)
      y: np.ndarray, shape (n_samples,)
      meta: list of dict, 每条样本的元信息 (ts_code, trade_date)
    """
    df = df.sort_values(["ts_code", "trade_date"])
    n_features = len(feature_cols)

    X_list, y_list, meta_list = [], [], []

    for code in stock_codes:
        stock_data = df[df["ts_code"] == code].sort_values("trade_date")

        if len(stock_data) < seq_len + PRED_LEN:
            continue  # 数据不足以构建一个窗口

        # 提取特征矩阵 (按时间排序)
        feat_mat = stock_data[feature_cols].values.astype(np.float32)  # (T, F)
        labels = stock_data["label_cs"].values.astype(np.float32)      # (T,)
        raw_labels = stock_data["label_raw"].values.astype(np.float32) # (T,) 原始收益率（用于评估）
        dates = stock_data["trade_date"].values

        # 填充 NaN (使用前向填充)
        feat_mat = _ffill_2d(feat_mat)

        T = len(feat_mat)
        for t in range(seq_len - 1, T - PRED_LEN):
            start = t - seq_len + 1
            end = t + 1
            window = feat_mat[start:end].copy()  # (seq_len, F)

            # 逐窗口 z-score 标准化 (防止数据泄露!)
            w_mean = window.mean(axis=0, keepdims=True)
            w_std = window.std(axis=0, keepdims=True) + 1e-8
            window = (window - w_mean) / w_std

            if np.isnan(window).any() or np.isnan(labels[t]):
                continue
            X_list.append(window)
            y_list.append(labels[t])
            meta_list.append({
                "ts_code": code,
                "trade_date": dates[t],
                "label_raw": float(raw_labels[t]),  # 原始收益率，用于评估 IC 和方向胜率
            })

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.float32)
    y_dir = np.array([1.0 if m["label_raw"] > 0 else 0.0 for m in meta_list], dtype=np.float32)

    print(f"[windows] seq_len={seq_len}, 样本数: {len(X):,}, "
          f"特征维度: ({seq_len}, {n_features})")
    print(f"[windows] 涨样本比例: {y_dir.mean():.2%}")
    return X, y, y_dir, meta_list


def _check_data_quality(X, y, name=""):
    """检查数据中是否存在 NaN/Inf"""
    x_nan = np.isnan(X).sum()
    x_inf = np.isinf(X).sum()
    y_nan = np.isnan(y).sum()
    y_inf = np.isinf(y).sum()
    total = x_nan + x_inf + y_nan + y_inf
    if total > 0:
        print(f"[警告] {name}: X NaN={x_nan}, X Inf={x_inf}, y NaN={y_nan}, y Inf={y_inf}")
    else:
        print(f"[数据检查] {name}: 无 NaN/Inf, 正常 ✓")


def _ffill_2d(mat):
    """对 2D 数组沿 axis=0 做前向填充 NaN，开头无法前向填充的用 0 填充"""
    mask = np.isnan(mat)
    if not mask.any():
        return mat
    idx = np.where(~mask, np.arange(mask.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    mat = mat[idx, np.arange(mask.shape[1])]
    # 开头仍然为 NaN 的位置（无法前向填充）填 0
    mat = np.nan_to_num(mat, nan=0.0)
    return mat


def split_train_val(X, y, meta, train_end_date, val_start_date):
    """
    按时间划分训练集和验证集。
    训练集: meta["trade_date"] <= train_end_date (且特征窗口完全在训练期内)
    验证集: meta["trade_date"] >= val_start_date
    """
    train_end = pd.Timestamp(train_end_date)
    val_start = pd.Timestamp(val_start_date)

    train_idx = []
    val_idx = []

    for i, m in enumerate(meta):
        d = pd.Timestamp(m["trade_date"])
        if d <= train_end:
            train_idx.append(i)
        elif d >= val_start:
            val_idx.append(i)

    X_train = X[train_idx]
    y_train = y[train_idx]
    X_val = X[val_idx]
    y_val = y[val_idx]

    print(f"[split] 训练集: {len(X_train):,} 样本, 验证集: {len(X_val):,} 样本")
    return X_train, y_train, X_val, y_val, train_idx, val_idx


# ============================================================
# PyTorch Dataset
# ============================================================
class StockDataset(Dataset):
    """
    股票滑动窗口数据集（用于评估/回测）。
    输入: (seq_len, n_features) 特征窗口
    输出: (X, y_reg) 特征和回归标签
    """

    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class TrainingDataset(StockDataset):
    """
    训练用数据集，额外返回方向标签 y_dir。
    输出: (X, y_reg, y_dir)
    """

    def __init__(self, X, y_reg, y_dir):
        super().__init__(X, y_reg)
        self.y_dir = torch.from_numpy(y_dir).float()

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.y_dir[idx]


def create_dataloaders(X_train, y_train, X_val, y_val, batch_size=BATCH_SIZE,
                       y_dir_train=None, y_dir_val=None):
    """
    创建训练和验证 DataLoader。
    如果提供 y_dir，使用 TrainingDataset（含方向标签）。
    """
    if y_dir_train is not None:
        train_dataset = TrainingDataset(X_train, y_train, y_dir_train)
    else:
        train_dataset = StockDataset(X_train, y_train)

    if y_dir_val is not None:
        val_dataset = TrainingDataset(X_val, y_val, y_dir_val)
    else:
        val_dataset = StockDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS if USE_PARALLEL else 0,
        pin_memory=(DEVICE == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=NUM_WORKERS if USE_PARALLEL else 0,
        pin_memory=(DEVICE == "cuda"),
    )
    print(f"[dataloader] 训练批次数: {len(train_loader)}, 验证批次数: {len(val_loader)}")
    return train_loader, val_loader


def save_dataset(X_train, y_train, X_val, y_val, train_idx, val_idx, meta,
                  y_dir_train=None, y_dir_val=None):
    """保存处理好的数据集"""
    data = {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "train_idx": train_idx, "val_idx": val_idx,
        "meta": meta,
        "pred_len": PRED_LEN,
        "feature_version": FEATURE_VERSION,
    }
    if y_dir_train is not None:
        data["y_dir_train"] = y_dir_train
        data["y_dir_val"] = y_dir_val
    path = os.path.join(PROCESSED_DIR, "dataset.npz")
    np.savez_compressed(path, **data)
    print(f"[save] 数据集已保存至 {path}")


def load_dataset():
    """加载已处理的数据集, 若 PRED_LEN 不匹配则返回 None 触发重新生成"""
    path = os.path.join(PROCESSED_DIR, "dataset.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)

    # 检查 PRED_LEN 是否与当前配置一致
    cached_pred_len = data.get("pred_len", None)
    if cached_pred_len is not None and cached_pred_len != PRED_LEN:
        print(f"[load] 缓存 PRED_LEN={cached_pred_len} != 当前配置 {PRED_LEN}, 将重新生成数据集")
        return None

    # 检查 FEATURE_VERSION 是否与当前配置一致
    cached_fv = data.get("feature_version", 1)
    try:
        current_fv = FEATURE_VERSION
    except NameError:
        current_fv = 1
    if cached_fv != current_fv:
        print(f"[load] 特征版本不匹配 (缓存={cached_fv}, 当前={current_fv}), 将重新生成数据集")
        return None

    result = {}
    for key in data.files:
        result[key] = data[key]
    print(f"[load] 数据集已从 {path} 加载")
    return result


def prepare_data(df, stock_codes):
    """
    主函数: 完整的数据准备流程。
    1. 构造标签
    2. 截面标准化标签
    3. 确定特征列
    4. 构建滑动窗口
    5. 划分训练/验证集
    6. 保存数据集

    返回: X_train, y_train, y_dir_train, X_val, y_val, y_dir_val, meta, train_idx, val_idx, feature_cols
    """
    # 检查缓存
    cached = load_dataset()
    if cached is not None:
        meta = cached["meta"]
        feature_cols = get_feature_columns(df)
        y_dir_train = cached.get("y_dir_train")
        y_dir_val = cached.get("y_dir_val")
        return (cached["X_train"], cached["y_train"], y_dir_train,
                cached["X_val"], cached["y_val"], y_dir_val,
                meta, cached["train_idx"], cached["val_idx"],
                feature_cols)

    # 1. 构造标签
    df = construct_labels(df)

    # 2. 截面标准化标签
    df = cross_sectional_normalize_labels(df)
    print(f"[prepare] label_cs: mean={df['label_cs'].mean():.4f}, std={df['label_cs'].std():.4f}")

    # 3. 确定特征列
    feature_cols = get_feature_columns(df)
    print(f"[prepare] 特征列 ({len(feature_cols)}): {feature_cols}")

    # 4. 构建滑动窗口
    X, y, y_dir, meta = build_sliding_windows(df, stock_codes, feature_cols)

    # 5. 划分训练/验证集
    X_train, y_train, X_val, y_val, train_idx, val_idx = split_train_val(
        X, y, meta, TRAIN_END, VAL_START
    )
    y_dir_train = y_dir[train_idx]
    y_dir_val = y_dir[val_idx]

    # 数据质量检查
    _check_data_quality(X_train, y_train, "训练集")
    _check_data_quality(X_val, y_val, "验证集")

    # 6. 保存
    save_dataset(X_train, y_train, X_val, y_val, train_idx, val_idx, meta,
                 y_dir_train, y_dir_val)

    return X_train, y_train, y_dir_train, X_val, y_val, y_dir_val, meta, train_idx, val_idx, feature_cols
