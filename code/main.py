"""
主入口脚本
---------
深度学习股票预测项目的完整流水线:
  python main.py              # 运行完整流水线 (预处理+训练+评估+回测)
  python main.py --preprocess # 仅数据预处理
  python main.py --train      # 仅训练模型
  python main.py --evaluate   # 仅评估 (需已完成预处理和训练)
  python main.py --backtest   # 仅回测 (需已完成预处理和训练)
  python main.py --predict    # 对最新数据做预测 (用于模拟交易)
  python main.py --full       # 完整流水线 (默认,不包括predict)
"""

import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
from config import *

warnings.filterwarnings("ignore")


def step_preprocess():
    """步骤1: 数据预处理"""
    print("\n" + "="*60)
    print("STEP 1: 数据预处理")
    print("="*60)

    from data_loader import build_dataset
    from features import add_all_features, get_feature_columns
    import pickle

    # 加载原始数据
    df, stock_codes, trade_dates = build_dataset()

    # 特征工程
    df = add_all_features(df)

    # 获取特征列
    feature_cols = get_feature_columns(df)
    print(f"[preprocess] 特征列数: {len(feature_cols)}")

    # 保存处理后的数据
    from data_loader import save_processed_data
    save_processed_data(df, "featured_data.pkl")

    # 保存特征列信息
    with open(os.path.join(PROCESSED_DIR, "feature_cols.pkl"), "wb") as f:
        pickle.dump(feature_cols, f)

    # 保存股票列表
    with open(os.path.join(PROCESSED_DIR, "stock_codes.pkl"), "wb") as f:
        pickle.dump(stock_codes, f)

    print(f"[preprocess] 数据预处理完成!")
    print(f"  股票数: {len(stock_codes)}")
    print(f"  交易日: {len(trade_dates)}")
    print(f"  特征数: {len(feature_cols)}")
    return df, stock_codes


def step_build_dataset(df, stock_codes):
    """步骤2: 构建滑动窗口数据集"""
    print("\n" + "="*60)
    print("STEP 2: 构建滑动窗口数据集")
    print("="*60)

    from dataset import prepare_data

    X_train, y_train, y_dir_train, X_val, y_val, y_dir_val, meta, train_idx, val_idx, feature_cols = \
        prepare_data(df, stock_codes)

    print(f"[dataset] 训练集: {X_train.shape}")
    print(f"[dataset] 验证集: {X_val.shape}")

    return X_train, y_train, y_dir_train, X_val, y_val, y_dir_val, meta, train_idx, val_idx, feature_cols


def step_train(X_train, y_train, X_val, y_val, n_features,
               y_dir_train=None, y_dir_val=None):
    """步骤3: 训练模型"""
    print("\n" + "="*60)
    print("STEP 3: 模型训练")
    print("="*60)

    from dataset import create_dataloaders
    from model import create_model
    from train import train_model, plot_loss_curves

    # 创建 DataLoader
    train_loader, val_loader = create_dataloaders(
        X_train, y_train, X_val, y_val,
        y_dir_train=y_dir_train, y_dir_val=y_dir_val
    )

    # 创建模型
    model = create_model(n_features)

    # 训练
    model, history = train_model(model, train_loader, val_loader)

    # 绘制损失曲线
    plot_loss_curves(history)

    return model


def step_evaluate(model, X_val, y_val, meta_val, featured_df):
    """步骤4: 模型评估 (meta_val 已与 X_val 对齐)"""
    print("\n" + "="*60)
    print("STEP 4: 模型评估")
    print("="*60)

    from evaluate import evaluate_model

    ic_series, ic_summary, direction_acc, quantile_returns, avg_returns = evaluate_model(
        model, X_val, y_val, meta_val
    )

    return ic_series, ic_summary, direction_acc, quantile_returns, avg_returns


def step_backtest(model, X_val, y_val, meta_val, df, stock_codes):
    """步骤5: 历史回测 (meta_val 已与 X_val 对齐)"""
    print("\n" + "="*60)
    print("STEP 5: 历史回测")
    print("="*60)

    from backtest import run_backtest, compare_with_benchmark
    from data_loader import load_index_data

    # 运行回测
    results, metrics = run_backtest(model, X_val, y_val, meta_val, df, stock_codes)

    # 加载基准指数并对比
    benchmark = load_index_data()
    if benchmark:
        compare_with_benchmark(results, benchmark)

    return results, metrics


def step_predict(model, df, stock_codes, feature_cols, device=DEVICE, picture_dir=None):
    """
    对最新数据做预测，输出推荐买入的股票。

    自动扫描 daily/ 文件夹找到最新交易日，预测该日之后 PRED_LEN 日的收益率。
    若 daily/ 中有比 processed 数据更新的日期，会自动加载并计算特征。
    """
    print("\n" + "="*60)
    print("STEP: 最新预测 (模拟交易使用)")
    print("="*60)

    from dataset import _ffill_2d
    from features import add_all_features
    from data_loader import load_daily_data, load_trade_calendar, load_basic_info
    import torch

    if picture_dir is None:
        picture_dir = PICTURE_DIR

    model = model.to(device)
    model.eval()

    # ---- 1. 找到 daily 文件夹中最新的交易日 ----
    import glob
    daily_files = glob.glob(os.path.join(DAILY_DIR, "*.csv"))
    if not daily_files:
        print("[predict] daily/ 目录为空，回退到 processed 数据")
        _predict_from_df(model, df, stock_codes, feature_cols, device, picture_dir)
        return

    daily_dates = sorted([
        os.path.splitext(os.path.basename(f))[0]
        for f in daily_files
    ])
    latest_daily_date = daily_dates[-1]
    latest_daily_dt = pd.to_datetime(latest_daily_date, format="%Y%m%d")
    print(f"daily/ 最新日期: {latest_daily_dt.strftime('%Y-%m-%d')}")

    # ---- 2. 找到预测目标日 (最新 daily 日期的下一个交易日) ----
    # 在 daily 日期之后多查几天
    lookahead_end = (latest_daily_dt + pd.Timedelta(days=10)).strftime("%Y%m%d")
    future_dates = load_trade_calendar(latest_daily_date, lookahead_end)
    future_dates = [d for d in future_dates if d > latest_daily_date]
    if future_dates:
        target_date_str = future_dates[0]
        target_date = pd.to_datetime(target_date_str, format="%Y%m%d")
    else:
        target_date_str = latest_daily_date
        target_date = latest_daily_dt
    print(f"预测目标日 (下一交易日): {target_date.strftime('%Y-%m-%d')}")

    # ---- 3. 确定需要加载的数据范围 ----
    # 特征计算需要足够历史 (MA60 + 缓冲), 向前多取 150 个交易日
    all_trade_dates = load_trade_calendar("20170101", latest_daily_date)
    load_start_idx = max(0, len(all_trade_dates) - 180)
    load_dates = all_trade_dates[load_start_idx:]

    # ---- 4. 加载原始 daily 数据并计算特征 ----
    print(f"[predict] 加载 daily 数据: {load_dates[0]} ~ {load_dates[-1]} ({len(load_dates)} 天)")
    daily_df = load_daily_data(load_dates, stock_codes)

    # 合并 basic info 获取股票名称
    try:
        basic_df = load_basic_info()
        daily_df = daily_df.merge(
            basic_df[["ts_code", "name"]], on="ts_code", how="left"
        )
    except Exception:
        pass

    # 计算特征，确保使用与训练时相同的特征列
    daily_df = add_all_features(daily_df)
    missing_cols = [c for c in feature_cols if c not in daily_df.columns]
    if missing_cols:
        print(f"[predict] 警告: {len(missing_cols)} 个训练特征在 daily 数据中缺失, 已填0")
        for col in missing_cols:
            daily_df[col] = 0.0

    # ---- 5. 构建窗口并预测 ----
    daily_df = daily_df.sort_values(["ts_code", "trade_date"])
    date_range = sorted(daily_df["trade_date"].unique())
    recent_dates = date_range[-SEQ_LEN:]
    recent_df = daily_df[daily_df["trade_date"].isin(recent_dates)]

    predictions = []
    for code in stock_codes:
        stock_data = recent_df[recent_df["ts_code"] == code].sort_values("trade_date")
        if len(stock_data) < SEQ_LEN:
            continue

        feat_mat = stock_data[feature_cols].values.astype(np.float32)
        feat_mat = _ffill_2d(feat_mat)

        if len(feat_mat) < SEQ_LEN:
            continue

        window = feat_mat[-SEQ_LEN:]
        w_mean = window.mean(axis=0, keepdims=True)
        w_std = window.std(axis=0, keepdims=True) + 1e-8
        window = (window - w_mean) / w_std

        X_tensor = torch.from_numpy(window).unsqueeze(0).to(device)

        with torch.no_grad():
            score, _ = model(X_tensor)
            score = score.item()

        # 获取股票名称
        name = ""
        stock_info = daily_df[daily_df["ts_code"] == code]
        if "name" in stock_info.columns and len(stock_info) > 0:
            name = stock_info["name"].iloc[0]

        predictions.append({
            "ts_code": code,
            "name": name,
            "score": score,
        })

    pred_df = pd.DataFrame(predictions).sort_values("score", ascending=False)
    print(f"\n预测目标日: {target_date.strftime('%Y-%m-%d')} (未来 {PRED_LEN} 日收益率)")
    print(f"数据截止日: {latest_daily_dt.strftime('%Y-%m-%d')}")
    print(f"\n推荐买入 (Top {TOP_N}):")
    for i, row in pred_df.head(TOP_N).iterrows():
        name_str = f" {row['name']}" if row.get("name") else ""
        print(f"  {i+1:2d}. {row['ts_code']}{name_str}  score={row['score']:.4f}")

    # ---- 6. 保存结果 ----
    date_str = target_date_str

    csv_path = os.path.join(PROCESSED_DIR, f"predictions_{date_str}.csv")
    pred_df.to_csv(csv_path, index=False)
    print(f"\n[predict] 预测结果已保存至 {csv_path}")

    # 绘制柱状图
    import matplotlib.pyplot as plt
    top_df = pred_df.head(TOP_N).copy()
    top_df["label"] = top_df.apply(
        lambda r: f"{r['ts_code']} {r.get('name', '')}", axis=1
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#e74c3c" if s > 0 else "#3498db" for s in top_df["score"]]
    ax.barh(range(len(top_df) - 1, -1, -1), top_df["score"].values, color=colors, edgecolor="white")
    ax.set_yticks(range(len(top_df)))
    ax.set_yticklabels(top_df["label"].values[::-1], fontsize=9)
    ax.set_xlabel("Prediction Score")
    ax.set_title(f"Top {TOP_N} Recommended Buys  |  目标日: {target_date.strftime('%Y-%m-%d')}")
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    img_path = os.path.join(picture_dir, f"predictions_{date_str}.png")
    plt.savefig(img_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[predict] 预测柱状图已保存至 {img_path}")

    return pred_df


def _predict_from_df(model, df, stock_codes, feature_cols, device, picture_dir):
    """回退方案: 使用 processed 数据做预测"""
    from dataset import _ffill_2d
    import torch

    df = df.sort_values(["ts_code", "trade_date"])
    latest_date = df["trade_date"].max()
    print(f"processed 数据最新日期: {latest_date}")

    date_range = sorted(df["trade_date"].unique())
    if len(date_range) < SEQ_LEN:
        print(f"[predict] 错误: 可用数据不足 {SEQ_LEN} 天")
        return None

    recent_dates = date_range[-SEQ_LEN:]
    recent_df = df[df["trade_date"].isin(recent_dates)]

    predictions = []
    for code in stock_codes:
        stock_data = recent_df[recent_df["ts_code"] == code].sort_values("trade_date")
        if len(stock_data) < SEQ_LEN:
            continue

        feat_mat = stock_data[feature_cols].values.astype(np.float32)
        feat_mat = _ffill_2d(feat_mat)

        if len(feat_mat) < SEQ_LEN:
            continue

        window = feat_mat[-SEQ_LEN:]
        w_mean = window.mean(axis=0, keepdims=True)
        w_std = window.std(axis=0, keepdims=True) + 1e-8
        window = (window - w_mean) / w_std

        X_tensor = torch.from_numpy(window).unsqueeze(0).to(device)

        with torch.no_grad():
            score, _ = model(X_tensor)
            score = score.item()

        name = df[df["ts_code"] == code]["name"].iloc[0] if "name" in df.columns else ""
        predictions.append({"ts_code": code, "name": name, "score": score})

    pred_df = pd.DataFrame(predictions).sort_values("score", ascending=False)
    print(f"\n推荐买入 (Top {TOP_N}):")
    for i, row in pred_df.head(TOP_N).iterrows():
        name_str = f" {row['name']}" if row.get("name") else ""
        print(f"  {i+1:2d}. {row['ts_code']}{name_str}  score={row['score']:.4f}")

    date_str = latest_date.strftime("%Y%m%d")
    csv_path = os.path.join(PROCESSED_DIR, f"predictions_{date_str}.csv")
    pred_df.to_csv(csv_path, index=False)
    print(f"\n[predict] 预测结果已保存至 {csv_path}")

    import matplotlib.pyplot as plt
    top_df = pred_df.head(TOP_N).copy()
    top_df["label"] = top_df.apply(lambda r: f"{r['ts_code']} {r.get('name', '')}", axis=1)
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#e74c3c" if s > 0 else "#3498db" for s in top_df["score"]]
    ax.barh(range(len(top_df) - 1, -1, -1), top_df["score"].values, color=colors, edgecolor="white")
    ax.set_yticks(range(len(top_df)))
    ax.set_yticklabels(top_df["label"].values[::-1], fontsize=9)
    ax.set_xlabel("Prediction Score")
    ax.set_title(f"Top {TOP_N} Recommended Buys  |  {latest_date.strftime('%Y-%m-%d')}")
    ax.axvline(x=0, color="gray", linestyle="--", alpha=0.5)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    img_path = os.path.join(picture_dir, f"predictions_{date_str}.png")
    plt.savefig(img_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[predict] 预测柱状图已保存至 {img_path}")

    return pred_df


def main():
    parser = argparse.ArgumentParser(description="深度学习股票预测项目")
    parser.add_argument("--full", action="store_true", default=True,
                        help="运行完整流水线 (默认)")
    parser.add_argument("--preprocess", action="store_true",
                        help="仅数据预处理")
    parser.add_argument("--train", action="store_true",
                        help="仅训练模型")
    parser.add_argument("--evaluate", action="store_true",
                        help="仅评估模型")
    parser.add_argument("--backtest", action="store_true",
                        help="仅历史回测")
    parser.add_argument("--predict", action="store_true",
                        help="对最新数据做预测")
    parser.add_argument("--model", type=str, default=None, choices=["lstm", "transformer"],
                        help="预测时使用的模型类型 (默认使用 config 中的 MODEL_TYPE)")

    args = parser.parse_args()

    # 如果指定了特定步骤，则取消 full 模式
    specific_steps = args.preprocess or args.train or args.evaluate or \
                     args.backtest or args.predict
    if specific_steps:
        args.full = False

    print("="*60)
    print("  深度学习股票趋势预测与模拟交易系统")
    print(f"  模型: {MODEL_TYPE}  |  设备: {DEVICE}")
    print(f"  股票池: {MAX_STOCKS} 只  |  回看窗口: {SEQ_LEN} 天")
    print("="*60)

    # ---- 仅预处理 ----
    if args.preprocess:
        df, stock_codes = step_preprocess()
        print("\n预处理完成!")
        return

    # ---- 预处理 (如果需要后续步骤) ----
    if args.full or args.train or args.evaluate or args.backtest or args.predict:
        import pickle

        # 尝试加载已处理的数据
        from data_loader import load_processed_data
        df = load_processed_data("featured_data.pkl")

        if df is None:
            df, stock_codes = step_preprocess()
        else:
            with open(os.path.join(PROCESSED_DIR, "stock_codes.pkl"), "rb") as f:
                stock_codes = pickle.load(f)
            print(f"[load] 已加载预处理数据: {len(df):,} 行")

        with open(os.path.join(PROCESSED_DIR, "feature_cols.pkl"), "rb") as f:
            feature_cols = pickle.load(f)

    # ---- 加载属性数据 (评估和回测需要) ----
    featured_df = df  # df 已经是带特征的完整数据

    # ---- 构建数据集 ----
    if args.full or args.train:
        X_train, y_train, y_dir_train, X_val, y_val, y_dir_val, meta, train_idx, val_idx, feature_cols = \
            step_build_dataset(df, stock_codes)
        n_features = X_train.shape[2]
        meta_val = [meta[i] for i in val_idx]
    else:
        # 尝试加载已有数据集 (评估、回测需要；预测不需要)
        from dataset import load_dataset
        data = load_dataset()
        if data is not None:
            X_train = data["X_train"]
            y_train = data["y_train"]
            X_val = data["X_val"]
            y_val = data["y_val"]
            y_dir_train = data.get("y_dir_train")
            y_dir_val = data.get("y_dir_val")
            meta = data["meta"]
            if "val_idx" in data:
                val_idx = data["val_idx"]
                meta_val = [meta[i] for i in val_idx]
            else:
                meta_val = meta[-len(X_val):] if len(meta) >= len(X_val) else meta
            n_features = X_train.shape[2]
        elif args.predict:
            n_features = len(feature_cols)
        else:
            print("未找到预处理数据，请先运行 --preprocess")
            return

    # ---- 仅训练 ----
    if args.train:
        model = step_train(X_train, y_train, X_val, y_val, n_features,
                          y_dir_train, y_dir_val)
        print("\n训练完成!")
        return

    # ---- 训练模型 ----
    if args.full:
        model = step_train(X_train, y_train, X_val, y_val, n_features,
                          y_dir_train, y_dir_val)

    # ---- 评估 ----
    if args.full or args.evaluate:
        if not args.full:
            # 加载已训练的模型
            from model import create_model
            from train import load_model
            model = create_model(n_features)
            model = load_model(model)

        step_evaluate(model, X_val, y_val, meta_val, featured_df)

    # ---- 回测 ----
    if args.full or args.backtest:
        if not args.full and not args.evaluate:
            from model import create_model
            from train import load_model
            model = create_model(n_features)
            model = load_model(model)

        step_backtest(model, X_val, y_val, meta_val, featured_df, stock_codes)

    # ---- 最新预测 ----
    if args.predict:
        from model import create_model
        from train import load_model

        pred_model_type = args.model if args.model else MODEL_TYPE
        pred_model_dir = os.path.join(PROJECT_DIR, "model", pred_model_type)
        pred_picture_dir = os.path.join(PROJECT_DIR, "picture", pred_model_type)
        os.makedirs(pred_picture_dir, exist_ok=True)

        checkpoint_path = os.path.join(pred_model_dir, "best_model.pth")
        model = create_model(n_features, model_type=pred_model_type)
        model = load_model(model, checkpoint_path)
        step_predict(model, df, stock_codes, feature_cols, picture_dir=pred_picture_dir)

    print("\n" + "="*60)
    print("  全部流程完成!")
    print("="*60)
    print(f"  模型文件: {os.path.join(MODEL_DIR, 'best_model.pth')}")
    print(f"  结果图片: {PICTURE_DIR}/")
    print(f"  处理数据: {PROCESSED_DIR}/")


if __name__ == "__main__":
    main()
