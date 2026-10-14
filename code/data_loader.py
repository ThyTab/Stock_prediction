"""
数据加载与预处理模块
-------------------
功能:
  1. 加载股票基础信息 (basic.csv) 并过滤 ST 股、北交所股票等
  2. 按日期范围合并每日量价数据 (daily/*.csv) 为统一时间序列
  3. 加载可选数据: 基本面指标、资金流向、指数数据
  4. 将处理后的数据缓存到 data/processed/ 避免重复读取
"""

import os
import pickle
import warnings
import pandas as pd
import numpy as np
from tqdm import tqdm
from config import *

warnings.filterwarnings("ignore")


def load_basic_info():
    """
    加载股票基础信息，返回 DataFrame。
    列: ts_code, symbol, name, area, industry, cnspell, market, list_date, act_name, act_ent_type
    """
    path = os.path.join(DATA_DIR, "basic.csv")
    df = pd.read_csv(path, dtype={"ts_code": str, "list_date": str})
    df["list_date"] = pd.to_datetime(df["list_date"], format="%Y%m%d", errors="coerce")
    print(f"[basic.csv] 共 {len(df):,} 只股票")
    return df


def load_trade_calendar(start_date, end_date):
    """
    加载交易日历，返回指定日期范围内的交易日列表。
    """
    path = os.path.join(DATA_DIR, "trade_cal.csv")
    cal = pd.read_csv(path, dtype={"cal_date": str, "is_open": str})
    cal["cal_date_dt"] = pd.to_datetime(cal["cal_date"], format="%Y%m%d")
    cal["is_open_int"] = cal["is_open"].astype(int)

    # 只保留交易日期
    open_days = cal[(cal["is_open_int"] == 1) &
                     (cal["cal_date_dt"] >= pd.Timestamp(start_date)) &
                     (cal["cal_date_dt"] <= pd.Timestamp(end_date))]
    dates = sorted(open_days["cal_date"].unique())
    print(f"[trade_cal] {start_date} ~ {end_date}: {len(dates)} 个交易日")
    return dates


def load_st_stocks():
    """
    加载 ST 股票列表，返回所有历史上被标记为 ST 的股票代码集合。
    """
    path = os.path.join(STOCK_ST_DIR)
    st_codes = set()
    if not os.path.isdir(path):
        print("[stock_st] 未找到 ST 数据目录，跳过 ST 过滤")
        return st_codes

    for fname in os.listdir(path):
        if fname.endswith(".csv"):
            fpath = os.path.join(path, fname)
            try:
                df = pd.read_csv(fpath, dtype={"ts_code": str})
                st_codes.update(df["ts_code"].unique())
            except Exception:
                pass
    print(f"[stock_st] 历史 ST 股票共 {len(st_codes)} 只")
    return st_codes


def filter_stocks(basic_df, st_codes=None):
    """
    过滤股票池:
      - 排除 ST 股票
      - 排除指定市场类型 (如北交所)
      - 排除上市日期晚于训练开始日期的股票
      - 可选: 按市值排序取前 MAX_STOCKS 只

    返回过滤后的 basic_df
    """
    df = basic_df.copy()

    # 排除 ST
    if EXCLUDE_ST and st_codes:
        df = df[~df["ts_code"].isin(st_codes)]

    # 排除指定市场
    if EXCLUDE_MARKETS:
        for mkt in EXCLUDE_MARKETS:
            df = df[df["market"] != mkt]

    # 排除上市过晚的股票 (训练开始后才上市)
    train_start_dt = pd.Timestamp(TRAIN_START)
    df = df[df["list_date"] <= train_start_dt]

    print(f"[filter] 过滤后 {len(df):,} 只股票")

    # 如果设置了最大股票数，按代码排序取前 N (保证可复现)
    if MAX_STOCKS and len(df) > MAX_STOCKS:
        df = df.sort_values("ts_code").head(MAX_STOCKS)
        print(f"[filter] 截取前 {MAX_STOCKS} 只股票")

    return df.reset_index(drop=True)


def load_daily_data(trade_dates, stock_codes):
    """
    读取 daily/ 目录下的每日 CSV，合并为统一 DataFrame。

    参数:
      trade_dates: 交易日列表 (格式 YYYYMMDD)
      stock_codes: 股票代码列表

    返回:
      DataFrame，列: ts_code, trade_date, open, high, low, close, pre_close,
                     change, pct_chg, vol, amount, vwap
    """
    stock_set = set(stock_codes)
    daily_dir = DAILY_DIR
    frames = []

    for date_str in tqdm(trade_dates, desc="加载每日数据"):
        fname = f"{date_str}.csv"
        fpath = os.path.join(daily_dir, fname)
        if not os.path.exists(fpath):
            continue

        df = pd.read_csv(fpath, dtype={"ts_code": str, "trade_date": str})
        # 只保留目标股票
        df = df[df["ts_code"].isin(stock_set)]
        if len(df) == 0:
            continue
        frames.append(df)

    if not frames:
        raise ValueError("未找到任何匹配的日频数据，请检查日期范围和股票池")

    merged = pd.concat(frames, ignore_index=True)
    merged["trade_date"] = pd.to_datetime(merged["trade_date"], format="%Y%m%d")
    merged = merged.sort_values(["ts_code", "trade_date"]).reset_index(drop=True)
    print(f"[daily] 共 {len(merged):,} 条日频记录")
    return merged


def load_index_data():
    """
    加载市场指数数据 (上证指数 / 沪深300 / 创业板指)，用于基准对比。

    优先从 processed/ 缓存加载；若缓存不存在则从原始 MARKET_DIR 读取并缓存。

    返回 dict: {指数代码: DataFrame}
    """
    import pickle

    cache_path = os.path.join(PROCESSED_DIR, "index_data.pkl")

    # 1. 优先从缓存加载
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            indices = pickle.load(f)
        print(f"[market] 从缓存加载了 {len(indices)} 个指数: {list(indices.keys())}")
        return indices

    # 2. 从原始目录加载
    index_dir = MARKET_DIR
    indices = {}
    if not os.path.isdir(index_dir):
        print("[market] 未找到指数数据目录，且无缓存")
        return indices

    for fname in os.listdir(index_dir):
        if fname.endswith(".csv"):
            code = fname.replace(".csv", "")
            fpath = os.path.join(index_dir, fname)
            df = pd.read_csv(fpath, dtype={"ts_code": str, "trade_date": str})
            df["trade_date"] = pd.to_datetime(df["trade_date"], format="%Y%m%d")
            df = df.sort_values("trade_date").reset_index(drop=True)
            indices[code] = df

    # 3. 保存缓存
    if indices:
        with open(cache_path, "wb") as f:
            pickle.dump(indices, f)
        print(f"[market] 加载了 {len(indices)} 个指数并缓存: {list(indices.keys())}")

    return indices


def load_metric_data(trade_dates, stock_codes):
    """
    加载基本面指标数据 (metric/ 目录)，为可选数据。
    返回 DataFrame 或 None。
    """
    metric_dir = METRIC_DIR
    if not USE_METRIC_DATA or not os.path.isdir(metric_dir):
        return None

    stock_set = set(stock_codes)
    frames = []
    for date_str in tqdm(trade_dates, desc="加载基本面数据"):
        fname = f"{date_str}.csv"
        fpath = os.path.join(metric_dir, fname)
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath, dtype={"ts_code": str, "trade_date": str})
        df = df[df["ts_code"].isin(stock_set)]
        if len(df) == 0:
            continue
        frames.append(df)

    if not frames:
        return None

    merged = pd.concat(frames, ignore_index=True)
    merged["trade_date"] = pd.to_datetime(merged["trade_date"], format="%Y%m%d")
    print(f"[metric] 共 {len(merged):,} 条基本面记录")
    return merged


def load_moneyflow_data(trade_dates, stock_codes):
    """
    加载资金流向数据 (moneyflow/ 目录)，为可选数据。
    返回 DataFrame 或 None。
    """
    mf_dir = MONEYFLOW_DIR
    if not USE_MONEYFLOW_DATA or not os.path.isdir(mf_dir):
        return None

    stock_set = set(stock_codes)
    frames = []
    for date_str in tqdm(trade_dates, desc="加载资金流向数据"):
        fname = f"{date_str}.csv"
        fpath = os.path.join(mf_dir, fname)
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath, dtype={"ts_code": str, "trade_date": str})
        df = df[df["ts_code"].isin(stock_set)]
        if len(df) == 0:
            continue
        frames.append(df)

    if not frames:
        return None

    merged = pd.concat(frames, ignore_index=True)
    merged["trade_date"] = pd.to_datetime(merged["trade_date"], format="%Y%m%d")
    print(f"[moneyflow] 共 {len(merged):,} 条资金流向记录")
    return merged


def save_processed_data(df, filename):
    """将处理后的 DataFrame 保存到 processed 目录"""
    path = os.path.join(PROCESSED_DIR, filename)
    df.to_pickle(path)
    print(f"[save] {path}")


def load_processed_data(filename):
    """从 processed 目录加载 DataFrame"""
    path = os.path.join(PROCESSED_DIR, filename)
    if os.path.exists(path):
        df = pd.read_pickle(path)
        print(f"[load] {path}, {len(df):,} 行")
        return df
    return None


# ============================================================
# 主加载流程: 一次性完成数据加载和合并
# ============================================================
def build_dataset():
    """
    主数据加载流程:
      1. 加载基础信息 & 过滤股票
      2. 加载日频数据 & 合并
      3. 可选: 合并基本面 / 资金流向数据
      4. 缓存处理结果

    返回:
      df: 合并后的完整 DataFrame
      stock_list: 过滤后的股票代码列表
      trade_dates: 交易日列表
    """
    # 缓存指数数据 (独立于 merged_data 缓存, 每次检查)
    load_index_data()

    # 检查缓存
    cache_file = "merged_data.pkl"
    cached = load_processed_data(cache_file)
    if cached is not None:
        stock_list = sorted(cached["ts_code"].unique())
        trade_dates = sorted(cached["trade_date"].dt.strftime("%Y%m%d").unique())
        return cached, stock_list, trade_dates

    # 1. 加载和过滤股票
    basic_df = load_basic_info()
    st_codes = load_st_stocks() if EXCLUDE_ST else set()
    stock_df = filter_stocks(basic_df, st_codes)
    stock_codes = sorted(stock_df["ts_code"].unique())
    print(f"[build] 股票池: {len(stock_codes)} 只")

    # 2. 获取交易日历
    train_dates = load_trade_calendar(TRAIN_START, TRAIN_END)
    val_dates = load_trade_calendar(VAL_START, VAL_END)
    all_dates = train_dates + val_dates

    # 3. 加载日频数据
    daily_df = load_daily_data(all_dates, stock_codes)

    # 4. 可选数据
    metric_df = load_metric_data(all_dates, stock_codes)
    moneyflow_df = load_moneyflow_data(all_dates, stock_codes)

    # 5. 合并
    df = daily_df.copy()
    if metric_df is not None:
        merge_cols = ["ts_code", "trade_date"]
        metric_cols = [c for c in metric_df.columns
                       if c not in df.columns or c in merge_cols]
        df = df.merge(metric_df[metric_cols], on=merge_cols, how="left")

    if moneyflow_df is not None:
        merge_cols = ["ts_code", "trade_date"]
        mf_cols = [c for c in moneyflow_df.columns
                   if c not in df.columns or c in merge_cols]
        df = df.merge(moneyflow_df[mf_cols], on=merge_cols, how="left")

    # 6. 缓存
    save_processed_data(df, cache_file)

    return df, stock_codes, all_dates


if __name__ == "__main__":
    # 测试: 运行数据加载
    df, stocks, dates = build_dataset()
    print(f"\n最终数据: {len(df):,} 行, {len(stocks):,} 只股票, {len(dates):,} 个交易日")
    print(f"列: {list(df.columns)}")
    print(df.head())
