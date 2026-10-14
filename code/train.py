"""
模型训练模块
-----------
功能:
  1. 训练循环 (MSE + 相关性辅助损失)
  2. 验证评估
  3. 早停 (Early Stopping) 和余弦退火学习率调度
  4. 模型保存与加载
  5. 损失曲线绘制
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import (
    ReduceLROnPlateau, CosineAnnealingWarmRestarts,
    LinearLR, SequentialLR,
)
import matplotlib.pyplot as plt
from config import *

# 兼容旧版 config.py 未定义的变量
try:
    OVERFIT_PATIENCE
except NameError:
    OVERFIT_PATIENCE = 5

try:
    CORRELATION_LOSS_WEIGHT
except NameError:
    CORRELATION_LOSS_WEIGHT = 0.1

try:
    CORR_WARMUP_EPOCHS
except NameError:
    CORR_WARMUP_EPOCHS = 10

try:
    DIRECTION_LOSS_WEIGHT
except NameError:
    DIRECTION_LOSS_WEIGHT = 0.3

try:
    DIR_WARMUP_EPOCHS
except NameError:
    DIR_WARMUP_EPOCHS = 5

try:
    LR_WARMUP_EPOCHS
except NameError:
    LR_WARMUP_EPOCHS = 5

try:
    USE_COSINE_SCHEDULER
except NameError:
    USE_COSINE_SCHEDULER = False

try:
    T_0
except NameError:
    T_0 = 10

try:
    T_MULT
except NameError:
    T_MULT = 2

try:
    MIN_LR
except NameError:
    MIN_LR = 1e-6


def pearson_corr_loss(pred, target):
    """
    计算批次内的 Pearson 相关系数，返回 1 - corr 作为损失。
    直接优化预测与目标的线性相关性，这正是 IC 的核心。
    """
    pred = pred.view(-1)
    target = target.view(-1)
    vx = pred - pred.mean()
    vy = target - target.mean()
    numerator = (vx * vy).sum()
    denominator = torch.sqrt((vx * vx).sum() * (vy * vy).sum()) + 1e-8
    corr = numerator / denominator
    return 1.0 - corr


def train_epoch(model, dataloader, criterion, optimizer, device, clip_grad=GRAD_CLIP,
                corr_weight=CORRELATION_LOSS_WEIGHT, dir_weight=DIRECTION_LOSS_WEIGHT):
    """单轮训练 (MSE + 相关性损失 + 方向分类损失)"""
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_corr = 0.0
    total_dir_loss = 0.0
    n_batches = 0
    dir_criterion = nn.BCEWithLogitsLoss()

    for X_batch, y_reg, y_dir in dataloader:
        X_batch = X_batch.to(device)
        y_reg = y_reg.to(device)
        y_dir = y_dir.to(device)

        optimizer.zero_grad()
        reg_pred, dir_logit = model(X_batch)

        mse = criterion(reg_pred, y_reg)
        corr = pearson_corr_loss(reg_pred, y_reg) if corr_weight > 0 else 0.0
        dir_loss = dir_criterion(dir_logit, y_dir) if dir_weight > 0 else 0.0

        loss = mse + corr_weight * corr + dir_weight * dir_loss
        loss.backward()

        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        optimizer.step()
        total_loss += loss.item()
        total_mse += mse.item()
        total_corr += corr.item() if corr_weight > 0 else 0.0
        total_dir_loss += dir_loss.item() if dir_weight > 0 else 0.0
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """验证 (MSE + 相关性 + 方向准确率)"""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_dir_preds, all_dir_labels = [], [], [], []
    n_batches = 0
    dir_criterion = nn.BCEWithLogitsLoss()

    for X_batch, y_reg, y_dir in dataloader:
        X_batch = X_batch.to(device)
        y_reg = y_reg.to(device)
        y_dir = y_dir.to(device)

        reg_pred, dir_logit = model(X_batch)

        mse = criterion(reg_pred, y_reg)
        corr = pearson_corr_loss(reg_pred, y_reg)
        dir_loss = dir_criterion(dir_logit, y_dir)

        loss = mse + CORRELATION_LOSS_WEIGHT * corr + DIRECTION_LOSS_WEIGHT * dir_loss

        total_loss += loss.item()
        all_preds.append(reg_pred.cpu().numpy())
        all_labels.append(y_reg.cpu().numpy())
        all_dir_preds.append((torch.sigmoid(dir_logit) > 0.5).float().cpu().numpy())
        all_dir_labels.append(y_dir.cpu().numpy())
        n_batches += 1

    avg_loss = total_loss / n_batches
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)
    dir_preds = np.concatenate(all_dir_preds)
    dir_labels = np.concatenate(all_dir_labels)

    corr = np.corrcoef(preds, labels)[0, 1] if len(preds) > 1 else 0
    dir_acc = (dir_preds == dir_labels).mean()

    return avg_loss, corr, dir_acc


def train_model(model, train_loader, val_loader, device=DEVICE):
    """
    完整训练流程 (MSE + 相关性损失 + 方向分类损失)。
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    scheduler = None
    scheduler_type = "none"
    if USE_SCHEDULER and USE_COSINE_SCHEDULER:
        warmup = LinearLR(optimizer, start_factor=0.01, total_iters=LR_WARMUP_EPOCHS)
        cosine = CosineAnnealingWarmRestarts(
            optimizer, T_0=T_0, T_mult=T_MULT, eta_min=MIN_LR
        )
        scheduler = SequentialLR(optimizer, [warmup, cosine],
                                 milestones=[LR_WARMUP_EPOCHS])
        scheduler_type = "warmup_cosine"
    elif USE_SCHEDULER:
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=LR_REDUCE_FACTOR,
            patience=LR_REDUCE_PATIENCE, min_lr=1e-6
        )
        scheduler_type = "plateau"

    history = {"train_loss": [], "val_loss": [], "val_corr": [], "val_dir_acc": []}
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    overfit_counter = 0
    prev_train_loss = None
    prev_val_loss = None
    best_model_path = os.path.join(MODEL_DIR, "best_model.pth")

    print(f"\n{'='*50}")
    print(f"开始训练 | 设备: {device} | 模型: {MODEL_TYPE}")
    print(f"训练批次数: {len(train_loader)}, 验证批次数: {len(val_loader)}")
    print(f"学习率调度: {scheduler_type}")
    print(f"损失权重: MSE=1.0, Corr={CORRELATION_LOSS_WEIGHT}, Dir={DIRECTION_LOSS_WEIGHT}")
    print(f"{'='*50}")
    print(f"\n模型结构:\n{model}")
    print(f"{'='*50}\n")

    for epoch in range(1, EPOCHS + 1):
        # 动态损失权重 (warmup)
        corr_w = min(1.0, epoch / CORR_WARMUP_EPOCHS) * CORRELATION_LOSS_WEIGHT
        dir_w = min(1.0, epoch / DIR_WARMUP_EPOCHS) * DIRECTION_LOSS_WEIGHT

        # 训练
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device,
            corr_weight=corr_w, dir_weight=dir_w
        )

        # 验证
        val_loss, val_corr, val_dir_acc = validate(model, val_loader, criterion, device)

        # 记录
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_corr"].append(val_corr)
        history["val_dir_acc"].append(val_dir_acc)

        # 学习率调度
        if scheduler is not None:
            if scheduler_type in ("warmup_cosine", "cosine_warm"):
                scheduler.step()
            else:
                scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.6f} | "
              f"Val Loss: {val_loss:.6f} | "
              f"Val Corr: {val_corr:.4f} | "
              f"Dir Acc: {val_dir_acc:.4f} | "
              f"LR: {current_lr:.2e}")

        # 早停 & 保存最佳模型
        if not np.isnan(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            overfit_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_corr": val_corr,
                "val_dir_acc": val_dir_acc,
            }, best_model_path)
            print(f"  >>> 保存最佳模型 (val_loss={val_loss:.6f}, dir_acc={val_dir_acc:.4f})")
        else:
            patience_counter += 1
            if (prev_train_loss is not None and prev_val_loss is not None
                    and not np.isnan(train_loss) and not np.isnan(val_loss)):
                if train_loss < prev_train_loss and val_loss > prev_val_loss:
                    overfit_counter += 1
                else:
                    overfit_counter = 0

        if patience_counter >= PATIENCE:
            print(f"\n早停触发! 最佳 Epoch: {best_epoch}, Val Loss: {best_val_loss:.6f}")
            break

        if overfit_counter >= OVERFIT_PATIENCE:
            print(f"\n过拟合检测触发! {overfit_counter} 轮连续 train↓ + val↑. "
                  f"最佳 Epoch: {best_epoch}, Val Loss: {best_val_loss:.6f}")
            break

        prev_train_loss = train_loss
        prev_val_loss = val_loss

    # 加载最佳模型
    if not os.path.exists(best_model_path):
        torch.save({
            "epoch": best_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": best_val_loss,
            "val_corr": 0.0,
            "val_dir_acc": 0.0,
        }, best_model_path)
        print(f"  >>> 未找到更优模型，保存当前模型作为回退")

    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"\n训练完成! 最佳模型来自 Epoch {best_epoch}")

    return model, history


def plot_loss_curves(history, save_path=None):
    """绘制训练/验证损失曲线和方向准确率"""
    if save_path is None:
        save_path = os.path.join(PICTURE_DIR, "loss_curve.png")

    n_metrics = 3 if "val_dir_acc" in history and len(history["val_dir_acc"]) > 0 else 2
    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5))
    if n_metrics == 2:
        axes = [axes, None] if not hasattr(axes, '__len__') else list(axes) + [None]
    elif not hasattr(axes, '__len__'):
        axes = [axes]

    # 损失曲线
    ax = axes[0]
    ax.plot(history["train_loss"], label="Train Loss", linewidth=1.5)
    ax.plot(history["val_loss"], label="Val Loss", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Combined Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 验证相关系数
    ax = axes[1]
    ax.plot(history["val_corr"], label="Val Correlation", color="green", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Pearson r")
    ax.set_title("Validation Correlation (Pred vs Label)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 方向准确率
    if n_metrics >= 3 and axes[2] is not None:
        ax = axes[2]
        ax.plot(history["val_dir_acc"], label="Val Dir Acc", color="darkorange", linewidth=1.5)
        ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Random")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Validation Direction Accuracy")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[plot] 损失曲线已保存至 {save_path}")


def load_model(model, checkpoint_path=None):
    """加载已训练的模型权重"""
    if checkpoint_path is None:
        checkpoint_path = os.path.join(MODEL_DIR, "best_model.pth")
    if not os.path.exists(checkpoint_path):
        print(f"[load] 未找到模型文件: {checkpoint_path}")
        return model
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    print(f"[load] 模型已加载 (val_loss={checkpoint.get('val_loss', 'N/A')})")
    return model
