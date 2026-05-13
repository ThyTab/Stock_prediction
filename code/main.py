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
  python main.py --full       # 完整流水线 (默认)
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

    X_train, y_train, X_val, y_val, meta, train_idx, val_idx, feature_cols = \
        prepare_data(df, stock_codes)

    print(f"[dataset] 训练集: {X_train.shape}")
    print(f"[dataset] 验证集: {X_val.shape}")

    return X_train, y_train, X_val, y_val, meta, train_idx, val_idx, feature_cols


def step_train(X_train, y_train, X_val, y_val, n_features):
    """步骤3: 训练模型"""
    print("\n" + "="*60)
    print("STEP 3: 模型训练")
    print("="*60)

    from dataset import create_dataloaders
    from model import create_model
    from train import train_model, plot_loss_curves

    # 创建 DataLoader
    train_loader, val_loader = create_dataloaders(X_train, y_train, X_val, y_val)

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


def step_predict(model, df, stock_codes, feature_cols, device=DEVICE):
    """
    对最新数据做预测，输出推荐买入的股票。
    用于模拟交易比赛。
    """
    print("\n" + "="*60)
    print("STEP: 最新预测 (模拟交易使用)")
    print("="*60)

    from dataset import build_sliding_windows, construct_labels, cross_sectional_normalize_labels
    import torch

    model = model.to(device)
    model.eval()

    # 对最新日期，取最后 SEQ_LEN 天的数据
    df = df.sort_values(["ts_code", "trade_date"])
    latest_date = df["trade_date"].max()
    print(f"最新数据日期: {latest_date}")

    # 找到包含最新日期的日期范围
    date_range = sorted(df["trade_date"].unique())
    if len(date_range) < SEQ_LEN:
        print(f"[predict] 错误: 可用数据不足 {SEQ_LEN} 天")
        return None

    # 取最后 SEQ_LEN 天
    recent_dates = date_range[-SEQ_LEN:]
    recent_df = df[df["trade_date"].isin(recent_dates)]

    # 为每只股票构建最新的窗口
    predictions = []
    for code in stock_codes:
        stock_data = recent_df[recent_df["ts_code"] == code].sort_values("trade_date")
        if len(stock_data) < SEQ_LEN:
            continue

        feat_mat = stock_data[feature_cols].values.astype(np.float32)
        # 填充 NaN
        from dataset import _ffill_2d
        feat_mat = _ffill_2d(feat_mat)

        if len(feat_mat) < SEQ_LEN:
            continue

        # 取最后 SEQ_LEN 行
        window = feat_mat[-SEQ_LEN:]

        # 窗口标准化
        w_mean = window.mean(axis=0, keepdims=True)
        w_std = window.std(axis=0, keepdims=True) + 1e-8
        window = (window - w_mean) / w_std

        X_tensor = torch.from_numpy(window).unsqueeze(0).to(device)  # (1, seq_len, F)

        with torch.no_grad():
            score = model(X_tensor).item()

        predictions.append({
            "ts_code": code,
            "score": score,
        })

    pred_df = pd.DataFrame(predictions).sort_values("score", ascending=False)
    print(f"\n推荐买入 (Top {TOP_N}):")
    for i, row in pred_df.head(TOP_N).iterrows():
        name = df[df["ts_code"] == row["ts_code"]]["name"].iloc[0] \
            if "name" in df.columns else ""
        print(f"  {i+1:2d}. {row['ts_code']} {name}  score={row['score']:.4f}")

    # 保存预测结果
    save_path = os.path.join(PROCESSED_DIR, "latest_predictions.csv")
    pred_df.to_csv(save_path, index=False)
    print(f"\n[predict] 预测结果已保存至 {save_path}")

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
        X_train, y_train, X_val, y_val, meta, train_idx, val_idx, feature_cols = \
            step_build_dataset(df, stock_codes)
        n_features = X_train.shape[2]
        # 切片验证集元信息
        meta_val = [meta[i] for i in val_idx]
    else:
        # 尝试加载已有数据集
        from dataset import load_dataset
        data = load_dataset()
        if data is not None:
            X_train = data["X_train"]
            y_train = data["y_train"]
            X_val = data["X_val"]
            y_val = data["y_val"]
            meta = data["meta"]
            # 如果有 train_idx/val_idx，使用它们；否则根据 X_train/X_val 长度推断
            if "val_idx" in data:
                val_idx = data["val_idx"]
                meta_val = [meta[i] for i in val_idx]
            else:
                # 兼容旧格式: 假定 meta 后 X_val 条对应验证集
                meta_val = meta[-len(X_val):] if len(meta) >= len(X_val) else meta
            n_features = X_train.shape[2]
        else:
            print("未找到预处理数据，请先运行 --preprocess")
            return

    # ---- 仅训练 ----
    if args.train:
        model = step_train(X_train, y_train, X_val, y_val, n_features)
        print("\n训练完成!")
        return

    # ---- 训练模型 ----
    if args.full:
        model = step_train(X_train, y_train, X_val, y_val, n_features)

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
        model = create_model(n_features)
        model = load_model(model)
        step_predict(model, df, stock_codes, feature_cols)

    print("\n" + "="*60)
    print("  全部流程完成!")
    print("="*60)
    print(f"  模型文件: {os.path.join(MODEL_DIR, 'best_model.pth')}")
    print(f"  结果图片: {PICTURE_DIR}/")
    print(f"  处理数据: {PROCESSED_DIR}/")


if __name__ == "__main__":
    main()
