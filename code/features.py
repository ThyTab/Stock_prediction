"""
特征工程模块
-----------
为每只股票的时间序列计算技术指标和衍生特征，包括:
  - 收益率特征 (日收益、对数收益、日内收益等)
  - 移动均线特征 (MA5/10/20/60 及其与收盘价的比例)
  - MACD 指标
  - RSI 指标
  - 布林带
  - 成交量特征
  - ATR (平均真实波幅)

所有计算均为时序操作，对每只股票独立计算，不会引入未来信息。
"""

import numpy as np
import pandas as pd
from config import *


def compute_returns(df):
    """
    计算各类收益率特征。
    注意: 使用 groupby + shift 确保每只股票独立计算，避免跨股票数据泄露。
    """
    df = df.copy()
    df = df.sort_values(["ts_code", "trade_date"])

    g = df.groupby("ts_code")

    # 日收益率 (基于收盘价)
    df["ret_1d"] = g["close"].pct_change()

    # 对数收益率
    df["log_ret"] = np.log(df["close"] / g["close"].shift(1))

    # 日内收益率: (close - open) / open
    df["intraday_ret"] = (df["close"] - df["open"]) / df["open"]

    # 隔夜收益率: (open - pre_close) / pre_close
    df["overnight_ret"] = (df["open"] - df["pre_close"]) / df["pre_close"]

    # 真实波动: (high - low) / close
    df["hl_spread"] = (df["high"] - df["low"]) / df["close"]

    # 上影线 / 下影线
    df["upper_shadow"] = (df["high"] - np.maximum(df["open"], df["close"])) / df["close"]
    df["lower_shadow"] = (np.minimum(df["open"], df["close"]) - df["low"]) / df["close"]

    return df


def compute_moving_averages(df):
    """
    计算移动均线及其与收盘价的比率。
    窗口: MA_WINDOWS (默认 [5, 10, 20, 60])
    """
    df = df.copy()
    g = df.groupby("ts_code")

    for w in MA_WINDOWS:
        ma_col = f"ma_{w}"
        df[ma_col] = g["close"].transform(lambda x: x.rolling(w, min_periods=1).mean())
        # 收盘价相对均线的偏离度
        df[f"close_ma_{w}_ratio"] = df["close"] / df[ma_col] - 1

    # 短期均线与长期均线的关系
    if len(MA_WINDOWS) >= 2:
        df["ma_5_20_ratio"] = df["ma_5"] / df["ma_20"] - 1
    if len(MA_WINDOWS) >= 4:
        df["ma_10_60_ratio"] = df["ma_10"] / df["ma_60"] - 1

    return df


def compute_macd(df, fast=12, slow=26, signal=9):
    """
    计算 MACD 指标。
    DIF = EMA(fast) - EMA(slow)
    DEA = EMA(DIF, signal)
    MACD 柱 = 2 * (DIF - DEA)
    """
    df = df.copy()
    g = df.groupby("ts_code")

    def _macd_group(grp):
        grp = grp.sort_values("trade_date")
        close = grp["close"].values
        ema_fast = _ema(close, fast)
        ema_slow = _ema(close, slow)
        dif = ema_fast - ema_slow
        dea = _ema(dif, signal)
        macd_hist = 2 * (dif - dea)
        return pd.DataFrame({
            "macd_dif": dif,
            "macd_dea": dea,
            "macd_hist": macd_hist,
        }, index=grp.index)

    result = g.apply(_macd_group, include_groups=False)
    # groupby.apply 可能返回多级索引，需重置
    if isinstance(result.index, pd.MultiIndex):
        result = result.reset_index(level=0, drop=True)

    for col in ["macd_dif", "macd_dea", "macd_hist"]:
        df[col] = result[col]

    # MACD 与收盘价的比率 (标准化)
    df["macd_dif_ratio"] = df["macd_dif"] / (df["close"] + 1e-8)

    return df


def _ema(x, span):
    """指数移动平均 (使用 pandas 风格 but in pure numpy)"""
    alpha = 2 / (span + 1)
    ema = np.zeros_like(x)
    ema[0] = x[0]
    for i in range(1, len(x)):
        ema[i] = alpha * x[i] + (1 - alpha) * ema[i - 1]
    return ema


def compute_rsi(df):
    """
    计算 RSI 指标。
    周期: RSI_PERIODS (默认 [6, 14, 24])
    """
    df = df.copy()
    g = df.groupby("ts_code")

    for period in RSI_PERIODS:
        def _rsi_group(grp, p=period):
            grp = grp.sort_values("trade_date")
            close = grp["close"].values
            delta = np.diff(close, prepend=close[0])
            gain = np.maximum(delta, 0)
            loss = np.maximum(-delta, 0)

            avg_gain = np.zeros_like(close)
            avg_loss = np.zeros_like(close)

            # 第一个有效值使用 SMA
            if len(close) > p:
                avg_gain[p - 1] = gain[:p].mean()
                avg_loss[p - 1] = loss[:p].mean()
                # 之后使用 Wilder 平滑
                for i in range(p, len(close)):
                    avg_gain[i] = (avg_gain[i - 1] * (p - 1) + gain[i]) / p
                    avg_loss[i] = (avg_loss[i - 1] * (p - 1) + loss[i]) / p

            rs = avg_gain / (avg_loss + 1e-10)
            rsi = 100 - (100 / (1 + rs))
            # 前 p-1 天无有效 RSI
            rsi[:p - 1] = np.nan
            return pd.Series(rsi, index=grp.index)

        rsi_series = g.apply(_rsi_group, include_groups=False)
        if isinstance(rsi_series.index, pd.MultiIndex):
            rsi_series = rsi_series.reset_index(level=0, drop=True)
        df[f"rsi_{period}"] = rsi_series

    return df


def compute_bollinger_bands(df, window=20, num_std=2):
    """
    计算布林带指标。
    返回 %B 和带宽指标。
    """
    df = df.copy()
    g = df.groupby("ts_code")

    ma = g["close"].transform(lambda x: x.rolling(window, min_periods=1).mean())
    std = g["close"].transform(lambda x: x.rolling(window, min_periods=1).std())

    upper = ma + num_std * std
    lower = ma - num_std * std

    # %B: (close - lower) / (upper - lower), 衡量价格在布林带中的相对位置
    df["bb_pct_b"] = (df["close"] - lower) / (upper - lower + 1e-8)
    # 带宽: (upper - lower) / ma, 衡量波动性
    df["bb_width"] = (upper - lower) / (ma + 1e-8)

    return df


def compute_atr(df, window=14):
    """
    计算 ATR (平均真实波幅)。
    """
    df = df.copy()
    g = df.groupby("ts_code")

    def _atr_group(grp):
        grp = grp.sort_values("trade_date")
        high, low, pre_close = grp["high"].values, grp["low"].values, grp["pre_close"].values

        tr = np.maximum(
            high - low,
            np.maximum(
                np.abs(high - pre_close),
                np.abs(low - pre_close),
            )
        )

        # EMA 平滑 TR
        atr = np.zeros_like(tr)
        atr[0] = tr[0]
        alpha = 2 / (window + 1)
        for i in range(1, len(tr)):
            atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]

        atr[:window - 1] = np.nan
        return pd.Series(atr, index=grp.index)

    atr_series = g.apply(_atr_group, include_groups=False)
    if isinstance(atr_series.index, pd.MultiIndex):
        atr_series = atr_series.reset_index(level=0, drop=True)
    df["atr"] = atr_series
    df["atr_ratio"] = df["atr"] / (df["close"] + 1e-8)  # ATR 相对价格

    return df


def compute_volume_features(df):
    """
    计算成交量相关特征。
    """
    df = df.copy()
    g = df.groupby("ts_code")

    # 成交量移动平均
    for w in [5, 20]:
        ma_col = f"vol_ma_{w}"
        df[ma_col] = g["vol"].transform(lambda x: x.rolling(w, min_periods=1).mean())
        df[f"vol_ratio_{w}"] = df["vol"] / (df[ma_col] + 1e-8)

    # 成交额移动平均
    df["amount_ma_5"] = g["amount"].transform(lambda x: x.rolling(5, min_periods=1).mean())
    df["amount_ratio_5"] = df["amount"] / (df["amount_ma_5"] + 1e-8)

    # 量价关系: 价涨量缩/价涨量增 等 (以过去5日对比)
    df["ret_5d"] = g["close"].pct_change(5)
    df["vol_change_5d"] = g["vol"].pct_change(5)
    df["price_vol_corr"] = g.apply(
        lambda x: x["ret_1d"].rolling(20).corr(x["vol"].pct_change()), include_groups=False
    ).reset_index(level=0, drop=True)

    return df


def compute_momentum_features(df):
    """
    计算动量特征: 多期历史收益率。
    """
    df = df.copy()
    g = df.groupby("ts_code")

    for period in [3, 5, 10, 20]:
        df[f"ret_{period}d"] = g["close"].pct_change(period)
        # 滚动收益率波动 (衡量近期收益的稳定性)
        df[f"ret_vol_{period}d"] = g["ret_1d"].transform(
            lambda x: x.rolling(period, min_periods=2).std()
        )

    return df


def add_all_features(df):
    """
    主函数: 为原始数据添加所有技术指标和衍生特征。

    参数:
      df: 原始合并数据 (来自 data_loader.build_dataset)

    返回:
      df: 添加了所有特征的 DataFrame
    """
    if not USE_TECHNICAL_INDICATORS:
        print("[features] 跳过技术指标计算 (USE_TECHNICAL_INDICATORS=False)")
        return df

    print("[features] 开始计算技术指标...")
    df = compute_returns(df)
    print("  ✓ 收益率特征")
    df = compute_moving_averages(df)
    print("  ✓ 移动均线特征")
    df = compute_macd(df)
    print("  ✓ MACD")
    df = compute_rsi(df)
    print("  ✓ RSI")
    df = compute_bollinger_bands(df)
    print("  ✓ 布林带")
    df = compute_atr(df)
    print("  ✓ ATR")
    df = compute_volume_features(df)
    print("  ✓ 成交量特征")
    df = compute_momentum_features(df)
    print("  ✓ 动量特征")

    print(f"[features] 最终特征数: {len(df.columns)}")
    return df


# ============================================================
# 获取最终用于模型的特征列名 (排除非特征列)
# ============================================================
EXCLUDE_COLS = {
    "ts_code", "symbol", "name", "trade_date", "area", "industry",
    "cnspell", "market", "list_date", "act_name", "act_ent_type",
    "index_code", "con_code", "weight",
    "label", "label_raw", "future_close", "label_cs",
}


def get_feature_columns(df):
    """返回所有可用于模型的特征列名"""
    return [c for c in df.columns if c not in EXCLUDE_COLS]
