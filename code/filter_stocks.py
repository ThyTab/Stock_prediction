# filter_stocks.py
"""
过滤股票：剔除 ST 股、北交所、已退市等不合格股票。
输入：预测结果 CSV 文件路径（默认使用最新生成的）
输出：过滤后的 CSV 文件（可直接用于交易）和打印推荐清单
"""

import os
import pandas as pd
from datetime import datetime

# ==================== 配置 ====================
# 预测结果目录（与 main.py 中 PROCESSED_DIR 一致）
PREDICTIONS_DIR = r"E:\大作业\data\processed"
# 基础信息文件（用于判断市场类型和 ST 状态）
BASIC_INFO_PATH = r"E:\大作业\data\A股数据\basic.csv"
# ST 股票列表目录（用于更精确的 ST 过滤）
ST_DIR = r"E:\大作业\data\A股数据\stock_st"
# 输出文件后缀
OUTPUT_SUFFIX = "_filtered"

# 排除的市场类型（北交所等）
EXCLUDE_MARKETS = ["北交所"]
# 是否排除 ST 股
EXCLUDE_ST = True

# ==================== 辅助函数 ====================
def load_basic_info():
    """加载股票基础信息，返回 DataFrame（ts_code, market, name）"""
    if not os.path.exists(BASIC_INFO_PATH):
        print(f"警告：未找到基础信息文件 {BASIC_INFO_PATH}，将跳过市场类型过滤")
        return None
    df = pd.read_csv(BASIC_INFO_PATH, dtype={"ts_code": str})
    # 保留必要列
    keep_cols = ["ts_code", "market", "name"]
    df = df[[c for c in keep_cols if c in df.columns]]
    return df

def load_st_stocks():
    """加载历史上所有 ST 股票代码集合"""
    if not EXCLUDE_ST:
        return set()
    if not os.path.isdir(ST_DIR):
        print("警告：未找到 ST 数据目录，将跳过 ST 过滤")
        return set()
    st_set = set()
    for fname in os.listdir(ST_DIR):
        if fname.endswith(".csv"):
            fpath = os.path.join(ST_DIR, fname)
            try:
                df = pd.read_csv(fpath, dtype={"ts_code": str})
                st_set.update(df["ts_code"].unique())
            except Exception as e:
                print(f"读取 {fname} 失败: {e}")
    print(f"已加载历史 ST 股票 {len(st_set)} 只")
    return st_set

def filter_stocks(pred_df, basic_df, st_set):
    """执行过滤"""
    original_count = len(pred_df)
    
    # 1. 过滤 ST 股
    if EXCLUDE_ST and st_set:
        pred_df = pred_df[~pred_df["ts_code"].isin(st_set)]
        print(f"剔除 ST 股后剩余 {len(pred_df)} 只")
    
    # 2. 过滤北交所等市场类型（如果有 basic_df）
    if basic_df is not None:
        # 合并市场信息
        pred_df = pred_df.merge(basic_df[["ts_code", "market", "name"]], on="ts_code", how="left")
        if EXCLUDE_MARKETS:
            for mkt in EXCLUDE_MARKETS:
                pred_df = pred_df[pred_df["market"] != mkt]
            print(f"剔除 {EXCLUDE_MARKETS} 后剩余 {len(pred_df)} 只")
    
    # 3. 可选：排除名称含 ST 的（防止漏网）
    if EXCLUDE_ST and "name" in pred_df.columns:
        pred_df = pred_df[~pred_df["name"].str.contains("ST", case=False, na=False)]
        print(f"剔除名称含 ST 后剩余 {len(pred_df)} 只")
    
    # 4. 确保 score 列存在，并排序
    if "score" in pred_df.columns:
        pred_df = pred_df.sort_values("score", ascending=False)
    
    # 输出过滤详情
    print(f"过滤前: {original_count} 只，过滤后: {len(pred_df)} 只")
    return pred_df

def get_latest_prediction_file():
    """自动获取最新的预测结果 CSV"""
    if not os.path.isdir(PREDICTIONS_DIR):
        raise FileNotFoundError(f"目录不存在: {PREDICTIONS_DIR}")
    files = [f for f in os.listdir(PREDICTIONS_DIR) if f.startswith("predictions_") and f.endswith(".csv")]
    if not files:
        raise FileNotFoundError("未找到任何 predictions_*.csv 文件，请先运行预测")
    # 按文件名中的日期排序，取最新
    files.sort(reverse=True)
    latest = os.path.join(PREDICTIONS_DIR, files[0])
    print(f"使用最新预测文件: {latest}")
    return latest

def main():
    # 1. 加载数据
    pred_path = get_latest_prediction_file()
    pred_df = pd.read_csv(pred_path)
    
    basic_df = load_basic_info()
    st_set = load_st_stocks()
    
    # 2. 过滤
    filtered_df = filter_stocks(pred_df, basic_df, st_set)
    
    # 3. 保存结果
    base, ext = os.path.splitext(pred_path)
    out_path = f"{base}{OUTPUT_SUFFIX}{ext}"
    filtered_df.to_csv(out_path, index=False)
    print(f"过滤后结果已保存至: {out_path}")
    
    # 4. 打印推荐清单（前30只）
    top_n = 30
    print(f"\n推荐买入 Top {top_n}（已过滤）：")
    for i, row in filtered_df.head(top_n).iterrows():
        name = row.get("name", "")
        market = row.get("market", "")
        score = row["score"]
        print(f"{i+1:3d}. {row['ts_code']} {name:8s} ({market})  score={score:.4f}")

if __name__ == "__main__":
    main()