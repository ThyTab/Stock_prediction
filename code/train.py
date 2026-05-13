"""
模型训练模块
-----------
功能:
  1. 训练循环 (MSE 损失)
  2. 验证评估
  3. 早停 (Early Stopping) 和学习率调度
  4. 模型保存与加载
  5. 损失曲线绘制
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
from config import *


def train_epoch(model, dataloader, criterion, optimizer, device, clip_grad=GRAD_CLIP):
    """单轮训练"""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        loss.backward()

        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    n_batches = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        pred = model(X_batch)
        loss = criterion(pred, y_batch)

        total_loss += loss.item()
        all_preds.append(pred.cpu().numpy())
        all_labels.append(y_batch.cpu().numpy())
        n_batches += 1

    avg_loss = total_loss / n_batches
    preds = np.concatenate(all_preds)
    labels = np.concatenate(all_labels)

    # 计算相关系数 (快速评估)
    corr = np.corrcoef(preds, labels)[0, 1] if len(preds) > 1 else 0

    return avg_loss, corr


def train_model(model, train_loader, val_loader, device=DEVICE):
    """
    完整训练流程，包含:
      - 训练循环
      - 验证
      - 早停
      - 学习率衰减
      - 保存最佳模型

    返回:
      model: 训练好的最佳模型 (已加载最佳权重)
      history: 训练历史记录 dict {train_loss, val_loss, val_corr}
    """
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    scheduler = None
    if USE_SCHEDULER:
        scheduler = ReduceLROnPlateau(
            optimizer, mode="min", factor=LR_REDUCE_FACTOR,
            patience=LR_REDUCE_PATIENCE, min_lr=1e-6
        )

    history = {"train_loss": [], "val_loss": [], "val_corr": []}
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    best_model_path = os.path.join(MODEL_DIR, "best_model.pth")

    print(f"\n{'='*50}")
    print(f"开始训练 | 设备: {device} | 模型: {MODEL_TYPE}")
    print(f"训练批次数: {len(train_loader)}, 验证批次数: {len(val_loader)}")
    print(f"{'='*50}\n")

    for epoch in range(1, EPOCHS + 1):
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)

        # 验证
        val_loss, val_corr = validate(model, val_loader, criterion, device)

        # 记录
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_corr"].append(val_corr)

        # 学习率调度
        if scheduler is not None:
            scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        # 打印
        print(f"Epoch {epoch:3d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.6f} | "
              f"Val Loss: {val_loss:.6f} | "
              f"Val Corr: {val_corr:.4f} | "
              f"LR: {current_lr:.2e}")

        # 早停 & 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_corr": val_corr,
            }, best_model_path)
            print(f"  >>> 保存最佳模型 (val_loss={val_loss:.6f})")
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"\n早停触发! 最佳 Epoch: {best_epoch}, Val Loss: {best_val_loss:.6f}")
            break

    # 加载最佳模型
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"\n训练完成! 最佳模型来自 Epoch {best_epoch}")

    return model, history


def plot_loss_curves(history, save_path=None):
    """绘制训练/验证损失曲线"""
    if save_path is None:
        save_path = os.path.join(PICTURE_DIR, "loss_curve.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 损失曲线
    ax = axes[0]
    ax.plot(history["train_loss"], label="Train Loss", linewidth=1.5)
    ax.plot(history["val_loss"], label="Val Loss", linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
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
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[load] 模型已加载 (val_loss={checkpoint.get('val_loss', 'N/A')})")
    return model
