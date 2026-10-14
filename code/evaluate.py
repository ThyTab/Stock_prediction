"""
模型评估模块
-----------
计算以下指标:
  1. IC (Information Coefficient): 预测分数与实际收益率在截面上的秩相关系数
  2. ICIR: IC 均值 / IC 标准差 (衡量预测稳定性)
  3. 方向胜率: 预测方向与实际方向一致的比率
  4. 分层收益: 按预测分数分组, 计算各组平均收益 (检验单调性)

输入要求:
  - 每个交易日截面上, 有所有股票的预测分数和实际收益率
  - 实际收益率为未经截面标准化的原始标签 (label_raw)
"""

import numpy as np
import pandas as pd
from scipy import stats
from config import *


def compute_ic(scores, returns, dates, method="spearman"):
    """
    计算 IC (Information Coefficient)。

    参数:
      scores:  (N,) 预测分数
      returns: (N,) 实际未来收益率 (未标准化)
      dates:   (N,) 每条样本的交易日期
      method:  "spearman" (秩相关) 或 "pearson" (线性相关)

    返回:
      ic_series: pd.Series, 每日的 IC 值
      ic_summary: dict, {mean, std, ir}
    """
    df = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "score": scores,
        "ret": returns,
    })

    daily_ic = {}
    for date, group in df.groupby("date"):
        if len(group) < 10:
            continue  # 股票太少, 跳过
        if method == "spearman":
            ic, _ = stats.spearmanr(group["score"], group["ret"])
        else:
            ic, _ = stats.pearsonr(group["score"], group["ret"])
        daily_ic[date] = ic

    ic_series = pd.Series(daily_ic).dropna()
    ic_mean = ic_series.mean()
    ic_std = ic_series.std()
    icir = ic_mean / ic_std if ic_std > 0 else 0
    ic_positive_ratio = (ic_series > 0).mean()

    summary = {
        "IC Mean": ic_mean,
        "IC Std": ic_std,
        "ICIR": icir,
        "IC > 0 Ratio": ic_positive_ratio,
        "Num Days": len(ic_series),
    }

    return ic_series, summary


def compute_direction_accuracy(scores, returns):
    """
    计算方向胜率: 预测方向 (score > 0 表示涨) 与实际方向 (return > 0) 一致的比率。
    注意: 模型训练于截面标准化标签, score>0 含义是"优于当日平均", 与绝对涨跌有差异。
    """
    pred_dir = scores > 0
    true_dir = returns > 0
    accuracy = (pred_dir == true_dir).mean()
    return accuracy


def compute_per_day_ranking_accuracy(scores, returns, dates, top_frac=0.3):
    """
    每日排名准确率: 在每个交易日, 模型得分最高的 top_frac 股票的平均收益
    是否高于得分最低的 top_frac 股票。这是对实战选股更有意义的指标。

    返回:
      accuracy: 高分组收益 > 低分组收益的天数占比
      avg_spread: 平均多空收益差
    """
    df = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "score": scores,
        "ret": returns,
    })

    wins = 0
    spreads = []
    total_days = 0
    for date, group in df.groupby("date"):
        if len(group) < 10:
            continue
        group = group.sort_values("score", ascending=False)
        n_top = max(1, int(len(group) * top_frac))
        top_ret = group.head(n_top)["ret"].mean()
        bottom_ret = group.tail(n_top)["ret"].mean()
        if top_ret > bottom_ret:
            wins += 1
        spreads.append(top_ret - bottom_ret)
        total_days += 1

    accuracy = wins / total_days if total_days > 0 else 0.5
    avg_spread = np.mean(spreads) if spreads else 0
    return accuracy, avg_spread


def compute_quantile_returns(scores, returns, dates, n_quantiles=5):
    """
    分层收益分析: 按预测分数从低到高分为 n_quantiles 组，
    计算每组每日的平均收益, 检验单调性。

    返回:
      quantile_returns: DataFrame, 每组每日的平均收益
      avg_returns: 每组在时间维度上的平均收益
    """
    df = pd.DataFrame({
        "date": pd.to_datetime(dates),
        "score": scores,
        "ret": returns,
    })

    results = []
    for date, group in df.groupby("date"):
        if len(group) < n_quantiles * 5:
            continue
        group = group.copy()
        group["quantile"] = pd.qcut(group["score"], n_quantiles,
                                     labels=False, duplicates="drop")
        for q in range(n_quantiles):
            q_group = group[group["quantile"] == q]
            if len(q_group) > 0:
                results.append({
                    "date": date,
                    "quantile": q + 1,  # 1 = 最低分, n = 最高分
                    "avg_return": q_group["ret"].mean(),
                })

    quantile_returns = pd.DataFrame(results)
    avg_returns = quantile_returns.groupby("quantile")["avg_return"].mean()

    return quantile_returns, avg_returns


def print_evaluation(ic_summary, direction_acc, quantile_avg_returns=None, ranking_acc=None, avg_spread=None):
    """格式化打印评估结果"""
    print(f"\n{'='*50}")
    print("模型评估结果")
    print(f"{'='*50}")
    print(f"IC 均值:     {ic_summary['IC Mean']:.4f}")
    print(f"IC 标准差:   {ic_summary['IC Std']:.4f}")
    print(f"ICIR:        {ic_summary['ICIR']:.4f}")
    print(f"IC > 0 率:   {ic_summary['IC > 0 Ratio']:.2%}")
    print(f"有效天数:    {ic_summary['Num Days']}")
    print(f"方向胜率:    {direction_acc:.4f}")
    if ranking_acc is not None:
        print(f"排名胜率:    {ranking_acc:.4f}  (每日Top得分 > Bottom得分的比例)")
    if avg_spread is not None:
        print(f"平均多空差:  {avg_spread:.6f}")

    if quantile_avg_returns is not None:
        print(f"\n分层收益 (低分 -> 高分):")
        for q, ret in quantile_avg_returns.items():
            print(f"  Q{q}: {ret:.6f}")
        # 最高分 - 最低分 (多空收益)
        spread = quantile_avg_returns.iloc[-1] - quantile_avg_returns.iloc[0]
        print(f"  多空收益差: {spread:.6f}")
    print(f"{'='*50}\n")


def evaluate_model(model, X, y, meta, device=DEVICE):
    """
    对模型进行完整评估。

    参数:
      model: 训练好的 PyTorch 模型
      X, y:  特征和标签 (y 为截面标准化后的标签 label_cs)
      meta:  元信息列表 (含 trade_date, ts_code, label_raw)
             注意: meta 必须包含 "label_raw" 键以提供原始收益率

    返回:
      ic_series, ic_summary, direction_acc, quantile_returns, avg_returns
    """
    import torch
    from torch.utils.data import DataLoader
    from dataset import StockDataset

    model = model.to(device)
    model.eval()

    dataset = StockDataset(X, y)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE * 2, shuffle=False)

    all_preds = []
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device)
            pred, _ = model(X_batch)
            all_preds.append(pred.cpu().numpy())

    preds = np.concatenate(all_preds)

    # 提取日期和原始收益率 (使用 label_raw 而非 label_cs, 确保评估指标有实际意义)
    dates = [m["trade_date"] for m in meta]
    raw_returns = np.array([m["label_raw"] for m in meta], dtype=np.float32)

    ic_series, ic_summary = compute_ic(preds, raw_returns, dates)
    direction_acc = compute_direction_accuracy(preds, raw_returns)
    ranking_acc, avg_spread = compute_per_day_ranking_accuracy(preds, raw_returns, dates)
    quantile_returns, avg_returns = compute_quantile_returns(preds, raw_returns, dates)

    print_evaluation(ic_summary, direction_acc, avg_returns, ranking_acc, avg_spread)

    return ic_series, ic_summary, direction_acc, quantile_returns, avg_returns
