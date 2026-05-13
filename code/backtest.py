"""
历史回测模块
-----------
基于模型预测分数，模拟真实交易流程:
  - 第1天: 等权买入得分最高的 TOP_N 只股票
  - 每日: 卖出持仓中得分最低的 TOP_K 只，买入得分最高的 TOP_K 只
  - 约束: T+1 (当日买入次日才能卖出)、手续费、滑点

输出指标:
  - 累计收益率曲线
  - 年化收益率
  - 夏普比率
  - 最大回撤
  - 与基准指数对比
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import *


class BacktestEngine:
    """
    股票回测引擎。

    用法:
      engine = BacktestEngine(initial_capital=1000000, top_n=20, top_k=2)
      engine.run(predictions_df, daily_data_df)
      metrics = engine.summary()
    """

    def __init__(self, initial_capital=INITIAL_CAPITAL, top_n=TOP_N, top_k=TOP_K,
                 commission=COMMISSION_RATE, slippage=SLIPPAGE, stamp_tax=STAMP_TAX):
        self.initial_capital = initial_capital
        self.top_n = top_n
        self.top_k = top_k
        self.commission = commission
        self.slippage = slippage
        self.stamp_tax = stamp_tax  # 仅卖出收取

        # 内部状态
        self.cash = initial_capital
        self.holdings = {}       # {ts_code: {"shares": int, "cost": float}}
        self.portfolio_values = []  # 每日总资产
        self.trades = []         # 交易记录
        self.daily_returns = []  # 日收益率

    def run(self, predictions_df, price_df):
        """
        执行回测。

        参数:
          predictions_df: 预测数据, 列 [trade_date, ts_code, score]
          price_df:       价格数据, 列 [trade_date, ts_code, close, ...]
                          (用于获取可交易状态和实际价格)

        返回:
          results_df: 每日组合表现
        """
        # 确保日期格式
        predictions_df = predictions_df.copy()
        predictions_df["trade_date"] = pd.to_datetime(predictions_df["trade_date"])

        price_df = price_df.copy()
        price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])

        dates = sorted(predictions_df["trade_date"].unique())
        print(f"[回测] 共 {len(dates)} 个交易日")

        for i, date in enumerate(dates):
            # 当日预测
            day_preds = predictions_df[predictions_df["trade_date"] == date].copy()
            day_preds = day_preds.dropna(subset=["score"])
            day_preds = day_preds.sort_values("score", ascending=False)

            if len(day_preds) == 0:
                self._record_day(date, price_df)
                continue

            # 获取当日可用股票 (有交易、非停牌)
            day_prices = price_df[price_df["trade_date"] == date]
            tradable = set(day_prices["ts_code"].unique())

            # 过滤: 只交易可用的股票
            day_preds = day_preds[day_preds["ts_code"].isin(tradable)]

            # 构建价格映射
            price_map = dict(zip(day_prices["ts_code"], day_prices["close"]))

            if i == 0:
                # 第1天: 建仓
                self._initial_build(day_preds, price_map, date, tradable)
            else:
                # 调仓
                self._rebalance(day_preds, price_map, date, tradable)

            # 记录当日组合价值
            self._record_day(date, price_df)

        return self._build_results()

    def _initial_build(self, day_preds, price_map, date, tradable):
        """首日等权建仓"""
        candidates = day_preds.head(self.top_n)
        if len(candidates) == 0:
            return

        capital_per_stock = self.cash / len(candidates)

        for _, row in candidates.iterrows():
            code = row["ts_code"]
            if code not in price_map or code not in tradable:
                continue

            buy_price = price_map[code] * (1 + self.slippage)
            max_shares = int(capital_per_stock / (buy_price * 100)) * 100  # A股100股整数倍

            if max_shares < 100:
                continue

            cost = max_shares * buy_price * (1 + self.commission)
            if cost > self.cash:
                # 调整股数
                max_shares = int(self.cash / (buy_price * (1 + self.commission)) / 100) * 100
                if max_shares < 100:
                    continue
                cost = max_shares * buy_price * (1 + self.commission)

            self.cash -= cost
            self.holdings[code] = {
                "shares": max_shares,
                "cost": buy_price,
            }
            self.trades.append({
                "date": date, "ts_code": code, "action": "BUY",
                "price": buy_price, "shares": max_shares,
            })

    def _rebalance(self, day_preds, price_map, date, tradable):
        """每日调仓: 卖出最低K, 买入最高K"""
        # 当前持仓中哪些可以卖出 (不是今天刚买的)
        hold_codes = set(self.holdings.keys()) & tradable
        if len(hold_codes) == 0 or self.top_k <= 0:
            return

        # 持仓股票的预测分数
        hold_scores = day_preds[day_preds["ts_code"].isin(hold_codes)]
        hold_scores = hold_scores.sort_values("score", ascending=True)

        # 卖出持仓中得分最低的 K 只
        sell_codes = hold_scores.head(self.top_k)["ts_code"].tolist()

        for code in sell_codes:
            if code not in self.holdings or code not in price_map:
                continue

            h = self.holdings[code]
            sell_price = price_map[code] * (1 - self.slippage)
            revenue = h["shares"] * sell_price
            # 扣除卖出手续费和印花税
            revenue *= (1 - self.commission - self.stamp_tax)

            self.cash += revenue
            self.trades.append({
                "date": date, "ts_code": code, "action": "SELL",
                "price": sell_price, "shares": h["shares"],
            })
            del self.holdings[code]

        # 买入得分最高的 K 只 (不在持仓中)
        already_hold = set(self.holdings.keys())
        buy_candidates = day_preds[~day_preds["ts_code"].isin(already_hold)]
        buy_candidates = buy_candidates[buy_candidates["ts_code"].isin(tradable)]
        buy_candidates = buy_candidates.head(self.top_k)

        if len(buy_candidates) > 0:
            capital_per_stock = self.cash / len(buy_candidates)

            for _, row in buy_candidates.iterrows():
                code = row["ts_code"]
                if code not in price_map:
                    continue

                buy_price = price_map[code] * (1 + self.slippage)
                max_shares = int(capital_per_stock / (buy_price * 100)) * 100

                if max_shares < 100:
                    continue

                cost = max_shares * buy_price * (1 + self.commission)
                if cost > self.cash:
                    max_shares = int(self.cash / (buy_price * (1 + self.commission)) / 100) * 100
                    if max_shares < 100:
                        continue
                    cost = max_shares * buy_price * (1 + self.commission)

                self.cash -= cost
                self.holdings[code] = {
                    "shares": max_shares,
                    "cost": buy_price,
                }
                self.trades.append({
                    "date": date, "ts_code": code, "action": "BUY",
                    "price": buy_price, "shares": max_shares,
                })

    def _record_day(self, date, price_df):
        """计算当日总资产"""
        day_prices = price_df[price_df["trade_date"] == date]
        price_map = dict(zip(day_prices["ts_code"], day_prices["close"]))

        stock_value = 0.0
        for code, h in self.holdings.items():
            cp = price_map.get(code, h["cost"])
            stock_value += h["shares"] * cp

        total_value = self.cash + stock_value
        self.portfolio_values.append({
            "date": date,
            "total_value": total_value,
            "cash": self.cash,
            "stock_value": stock_value,
            "n_holdings": len(self.holdings),
        })

    def _build_results(self):
        """构建回测结果 DataFrame"""
        df = pd.DataFrame(self.portfolio_values)
        df["daily_return"] = df["total_value"].pct_change()
        df["cumulative_return"] = df["total_value"] / self.initial_capital - 1
        self.daily_returns = df["daily_return"].dropna().values
        return df

    def summary(self, benchmark_returns=None):
        """
        计算回测摘要指标。

        返回 dict:
          - 总收益率
          - 年化收益率
          - 年化波动率
          - 夏普比率
          - 最大回撤
          - 胜率 (日收益 > 0 的比例)
          - 累计收益曲线
        """
        total_return = self.portfolio_values[-1]["total_value"] / self.initial_capital - 1
        n_days = len(self.daily_returns)

        if n_days == 0:
            return {"总收益率": total_return}

        mu = np.mean(self.daily_returns)
        sigma = np.std(self.daily_returns)

        # 年化 (假设一年250个交易日)
        annual_return = (1 + mu) ** 250 - 1
        annual_vol = sigma * np.sqrt(250)
        sharpe = (mu / sigma) * np.sqrt(250) if sigma > 0 else 0

        # 最大回撤
        cumulative = np.cumprod(1 + np.array(self.daily_returns))
        peak = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - peak) / peak
        max_dd = drawdown.min()

        # 胜率
        win_rate = (np.array(self.daily_returns) > 0).mean()

        # 超额收益 (相对于基准)
        excess_return = None
        info_ratio = None
        if benchmark_returns is not None:
            excess = np.array(self.daily_returns) - np.array(benchmark_returns)
            excess_return = np.mean(excess) * 250
            info_ratio = (np.mean(excess) / np.std(excess)) * np.sqrt(250) if np.std(excess) > 0 else 0

        metrics = {
            "总收益率": f"{total_return:.2%}",
            "年化收益率": f"{annual_return:.2%}",
            "年化波动率": f"{annual_vol:.2%}",
            "夏普比率": f"{sharpe:.4f}",
            "最大回撤": f"{max_dd:.2%}",
            "日胜率": f"{win_rate:.2%}",
            "交易天数": n_days,
        }
        if excess_return is not None:
            metrics["超额年化收益"] = f"{excess_return:.2%}"
            metrics["信息比率"] = f"{info_ratio:.4f}"

        # 保存更多内部指标供后续使用
        self._raw_metrics = {
            "total_return": total_return,
            "annual_return": annual_return,
            "annual_vol": annual_vol,
            "sharpe": sharpe,
            "max_drawdown": max_dd,
            "win_rate": win_rate,
            "cumulative": cumulative,
            "drawdown": drawdown,
            "daily_returns": np.array(self.daily_returns),
        }

        return metrics


def run_backtest(model, X, y, meta, df, stock_codes, device=DEVICE):
    """
    完整回测流程:
      1. 用模型预测所有样本的分数
      2. 构建预测 DataFrame
      3. 运行回测引擎
      4. 计算指标并绘图

    参数:
      model:  训练好的模型
      X, y:   验证集数据
      meta:    元信息 (date, ts_code 等)
      df:      原始 DataFrame (含价格信息)
      stock_codes: 股票列表

    返回:
      results: 回测结果 DataFrame
      metrics: 指标 dict
    """
    import torch
    from torch.utils.data import DataLoader
    from dataset import StockDataset

    print("\n" + "="*50)
    print("开始历史回测")
    print("="*50)

    model = model.to(device)
    model.eval()

    # 1. 预测
    dataset = StockDataset(X, y)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE * 2, shuffle=False)

    all_preds = []
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device)
            pred = model(X_batch)
            all_preds.append(pred.cpu().numpy())

    preds = np.concatenate(all_preds)

    # 2. 构建预测 DataFrame
    predictions_df = pd.DataFrame({
        "trade_date": [m["trade_date"] for m in meta],
        "ts_code": [m["ts_code"] for m in meta],
        "score": preds,
    })

    # 3. 准备价格数据 (只保留需要的列)
    price_df = df[["trade_date", "ts_code", "close"]].copy()
    price_df["trade_date"] = pd.to_datetime(price_df["trade_date"])

    # 4. 运行回测
    engine = BacktestEngine()
    results = engine.run(predictions_df, price_df)

    # 5. 指标
    metrics = engine.summary()

    print("\n回测指标:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # 6. 绘图
    plot_backtest_results(results, engine)

    return results, metrics


def plot_backtest_results(results, engine):
    """绘制回测结果图"""
    save_path = os.path.join(PICTURE_DIR, "backtest_results.png")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    raw = engine._raw_metrics

    # 累计收益
    ax = axes[0, 0]
    ax.plot(results["date"], raw["cumulative"], linewidth=1.5)
    ax.axhline(y=1, color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Cumulative Return")
    ax.set_ylabel("Portfolio Value / Initial")
    ax.grid(True, alpha=0.3)

    # 回撤
    ax = axes[0, 1]
    ax.fill_between(range(len(raw["drawdown"])), raw["drawdown"], 0,
                     color="red", alpha=0.3)
    ax.plot(raw["drawdown"], color="red", linewidth=1)
    ax.set_title(f"Drawdown (Max: {raw['max_drawdown']:.2%})")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)

    # 日收益分布
    ax = axes[1, 0]
    ax.hist(raw["daily_returns"], bins=50, color="steelblue", alpha=0.7, density=True)
    ax.axvline(x=0, color="red", linestyle="--", alpha=0.5)
    ax.set_title(f"Daily Returns Distribution\nSharpe: {raw['sharpe']:.4f}")
    ax.set_xlabel("Daily Return")
    ax.grid(True, alpha=0.3)

    # 持仓数变化
    ax = axes[1, 1]
    ax.plot(results["date"], results["n_holdings"], linewidth=1.5, color="green")
    ax.set_title("Number of Holdings Over Time")
    ax.set_ylabel("Stocks Held")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] 回测结果图已保存至 {save_path}")


def compare_with_benchmark(results, benchmark_data):
    """
    与基准指数对比。

    参数:
      results: 回测结果 DataFrame (含 date, daily_return)
      benchmark_data: dict {指数名称: DataFrame}, 含 close 列

    返回:
      对比图 (保存到 picture/)
    """
    if not benchmark_data:
        return

    save_path = os.path.join(PICTURE_DIR, "benchmark_comparison.png")
    fig, ax = plt.subplots(figsize=(12, 6))

    # 策略收益
    cum_ret = np.cumprod(1 + results["daily_return"].fillna(0).values)
    ax.plot(results["date"], cum_ret, linewidth=2, label="Strategy")

    # 各指数
    for name, bm_df in benchmark_data.items():
        bm_df = bm_df.copy()
        bm_df["trade_date"] = pd.to_datetime(bm_df["trade_date"])
        bm_df["ret"] = bm_df["close"].pct_change()
        # 对齐日期
        merged = results[["date"]].merge(
            bm_df[["trade_date", "ret"]],
            left_on="date", right_on="trade_date", how="left"
        )
        cum_bm = np.cumprod(1 + merged["ret"].fillna(0).values)
        ax.plot(results["date"], cum_bm, linewidth=1.5, linestyle="--", label=name)

    ax.axhline(y=1, color="gray", linestyle=":", alpha=0.5)
    ax.set_title("Strategy vs. Benchmarks")
    ax.set_ylabel("Cumulative Return")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] 基准对比图已保存至 {save_path}")
