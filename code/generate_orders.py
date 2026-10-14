# generate_orders.py
"""
自动生成买入订单（最终版）
- 读取最新预测结果 CSV（按 score 降序）
- 取前 N 只股票（N=10）
- 从最新 daily 文件获取昨收价作为参考价格
- softmax 权重分配资金，并预留佣金（0.03%双向）
- 输出股数（100股整数倍），循环分配剩余现金直至无法再加仓
- 确保总资金 + 佣金 ≤ 总资金（预留约 0.06% 资金作为佣金安全垫）
- 保存订单 CSV，并打印详细估算
"""

import os
import glob
import pandas as pd
import numpy as np

# ========== 配置 ==========
TOTAL_CAPITAL = 1000000          # 总资金 100 万
COMMISSION_RATE = 0.0003         # 佣金率 万三（买卖双向）
STAMP_TAX_RATE = 0.0005          # 印花税 万分之五（仅卖出，此处用于预留，买入时不需）
# 为了安全，预留总资金 * (COMMISSION_RATE*2 + STAMP_TAX_RATE) 作为交易费用
# 但买入时只需预留佣金，卖出费用可在卖出时从收益中扣除，因此这里只预留买入佣金
RESERVE_RATIO = COMMISSION_RATE   # 买入时预留佣金比例（实际成交额*佣金率）
TOP_N = 10
PREDICTIONS_DIR = r"E:\大作业\data\processed"
DAILY_DIR = r"E:\大作业\data\A股数据\daily"
OUTPUT_DIR = PREDICTIONS_DIR

def get_latest_predictions():
    files = glob.glob(os.path.join(PREDICTIONS_DIR, "predictions_*.csv"))
    if not files:
        raise FileNotFoundError("未找到任何 predictions_*.csv 文件，请先运行预测。")
    files.sort(reverse=True)
    latest = files[0]
    print(f"使用预测文件: {latest}")
    return latest

def get_latest_daily_prices():
    files = glob.glob(os.path.join(DAILY_DIR, "*.csv"))
    if not files:
        raise FileNotFoundError("未找到任何 daily 文件，请同步数据。")
    files.sort(reverse=True)
    latest = files[0]
    print(f"使用参考价格文件: {latest}")
    df = pd.read_csv(latest, dtype={"ts_code": str})
    price_df = df[["ts_code", "close"]].copy()
    price_df.columns = ["ts_code", "price"]
    return price_df

def softmax_weights(scores):
    exp_s = np.exp(scores - np.max(scores))
    return exp_s / np.sum(exp_s)

def distribute_remaining_cash(orders_df, remaining_cash):
    """
    循环分配剩余现金：按排名顺序（从第一名开始）每次给当前股票增加 100 股，
    直到剩余现金无法再买任何一只股票（小于最小股价*100）。
    返回调整后的 orders_df 和最终剩余现金。
    """
    if remaining_cash <= 0:
        return orders_df, remaining_cash
    df = orders_df.copy()
    df = df.sort_index()
    shares = df["shares"].values
    prices = df["price"].values
    while True:
        affordable = []
        for i, (p, s) in enumerate(zip(prices, shares)):
            cost_one_lot = p * 100
            if remaining_cash >= cost_one_lot:
                affordable.append((i, cost_one_lot))
        if not affordable:
            break
        affordable.sort(key=lambda x: x[0])
        idx, cost = affordable[0]
        shares[idx] += 100
        remaining_cash -= cost
    df["shares"] = shares
    df["actual_amount"] = df["shares"] * df["price"]
    return df, remaining_cash

def compute_orders(pred_df, price_df, total_capital, top_n):
    # 取前 top_n 只股票
    top_stocks = pred_df.head(top_n).copy()
    top_stocks = top_stocks.merge(price_df, on="ts_code", how="left")
    top_stocks = top_stocks.dropna(subset=["price"])
    if len(top_stocks) < top_n:
        print(f"警告：只有 {len(top_stocks)} 只股票有价格，将使用这些股票。")
    
    scores = top_stocks["score"].values
    weights = softmax_weights(scores)
    
    # 预留资金用于支付佣金（买入时一次性收取）
    # 佣金 = 成交金额 * COMMISSION_RATE，且成交金额未知，需迭代
    # 简单方法：减少总资金用于股票购买的比例，预留 0.05% 作为缓冲
    reserve_fund = total_capital * 0.0005   # 预留 500 元，足够支付佣金（按 100 万算佣金约 300 元）
    available_for_stocks = total_capital - reserve_fund
    
    top_stocks["target_amount"] = available_for_stocks * weights
    
    # 初始股数（向下取整到100股）
    top_stocks["shares"] = (top_stocks["target_amount"] / top_stocks["price"] // 100) * 100
    top_stocks["shares"] = top_stocks["shares"].clip(lower=100)
    top_stocks["actual_amount"] = top_stocks["shares"] * top_stocks["price"]
    
    # 调整总金额不超过 available_for_stocks
    total_actual = top_stocks["actual_amount"].sum()
    if total_actual > available_for_stocks:
        ratio = available_for_stocks / total_actual
        top_stocks["shares"] = (top_stocks["shares"] * ratio // 100) * 100
        top_stocks["shares"] = top_stocks["shares"].clip(lower=100)
        top_stocks["actual_amount"] = top_stocks["shares"] * top_stocks["price"]
        total_actual = top_stocks["actual_amount"].sum()
    
    remaining_cash = available_for_stocks - total_actual
    # 循环分配剩余现金（用于加仓）
    orders_df, remaining_cash = distribute_remaining_cash(top_stocks, remaining_cash)
    
    # 最终总花费（股票金额）
    total_stock_cost = orders_df["actual_amount"].sum()
    # 估算佣金 = total_stock_cost * COMMISSION_RATE
    estimated_commission = total_stock_cost * COMMISSION_RATE
    # 总支出 = 股票金额 + 佣金
    total_expense = total_stock_cost + estimated_commission
    final_remaining = total_capital - total_expense
    
    print(f"总资金: {total_capital:.2f}")
    print(f"股票总金额: {total_stock_cost:.2f}")
    print(f"预估佣金(买入): {estimated_commission:.2f}")
    print(f"总支出(含佣金): {total_expense:.2f}")
    print(f"剩余现金(含未用佣金预留): {final_remaining:.2f}")
    
    return orders_df[["ts_code", "name", "price", "shares", "actual_amount"]], final_remaining

def main():
    pred_path = get_latest_predictions()
    pred_df = pd.read_csv(pred_path)
    pred_df = pred_df.sort_values("score", ascending=False)
    
    price_df = get_latest_daily_prices()
    
    orders, remaining = compute_orders(pred_df, price_df, TOTAL_CAPITAL, TOP_N)
    
    print("\n========== 买入订单 ==========")
    print(f"{'代码':<10} {'名称':<8} {'参考价':<8} {'股数':<6} {'金额':<10}")
    for _, row in orders.iterrows():
        print(f"{row['ts_code']:<10} {row['name']:<8} {row['price']:.2f}   {int(row['shares']):<6} {row['actual_amount']:.2f}")
    print(f"剩余现金(扣除佣金后): {remaining:.2f} 元")
    print("==============================\n")
    print("说明：")
    print("1. 参考价为前一交易日收盘价，实际下单请以实时价格为准，股数不变。")
    print("2. 已预留约0.05%资金用于支付买入佣金，剩余现金为正说明资金足够。")
    print("3. 若实际开盘价高于参考价，可能导致资金不足，建议将前1-2只股票各减100股。")
    
    order_path = os.path.join(OUTPUT_DIR, f"orders_{pd.Timestamp.now().strftime('%Y%m%d')}.csv")
    orders.to_csv(order_path, index=False, encoding='utf-8-sig')
    print(f"订单已保存至: {order_path}")

if __name__ == "__main__":
    main()