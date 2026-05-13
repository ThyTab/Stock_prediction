"""
深度学习模型定义模块
-------------------
提供两种模型架构:
  1. LSTM + Attention  — 双向 LSTM + 注意力池化 (默认推荐)
  2. Transformer       — Transformer 编码器 + 位置编码

通过 config.py 中的 MODEL_TYPE 切换: "lstm" | "transformer"
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import *


# ============================================================
# LSTM + Attention
# ============================================================
class AttentionPooling(nn.Module):
    """注意力池化: 对 LSTM 各时间步输出加权求和"""

    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, lstm_out):
        attn_scores = self.attn(lstm_out).squeeze(-1)      # (B, seq_len)
        attn_weights = F.softmax(attn_scores, dim=1)        # (B, seq_len)
        context = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)
        return context, attn_weights


class LSTMModel(nn.Module):
    """
    LSTM + 注意力池化。

    结构: Input -> Linear -> LSTM -> AttentionPool -> MLP Head -> Score
    """

    def __init__(self, input_dim, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
                 dropout=DROPOUT, bidirectional=BIDIRECTIONAL):
        super().__init__()
        self.num_directions = 2 if bidirectional else 1

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size=hidden_dim, hidden_size=hidden_dim,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_dim * self.num_directions
        self.attention = AttentionPooling(lstm_out_dim)
        self.head = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                n = param.size(0)
                param.data[n // 4: n // 2].fill_(1.0)

    def forward(self, x):
        x = self.input_proj(x)                  # (B, seq_len, hidden_dim)
        lstm_out, _ = self.lstm(x)              # (B, seq_len, hidden_dim * D)
        context, _ = self.attention(lstm_out)   # (B, hidden_dim * D)
        return self.head(context).squeeze(-1)


# ============================================================
# Transformer
# ============================================================
class PositionalEncoding(nn.Module):
    """正弦余弦位置编码"""

    def __init__(self, d_model, max_len=500, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class TransformerModel(nn.Module):
    """
    Transformer 编码器。

    结构: Input -> Linear -> PositionalEncoding -> Encoder -> Mean Pool -> MLP Head -> Score
    """

    def __init__(self, input_dim, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
                 num_heads=NUM_HEADS, dropout=DROPOUT):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4, dropout=dropout,
            activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        x = self.input_proj(x)          # (B, seq_len, hidden_dim)
        x = self.pos_encoder(x)
        x = self.encoder(x)             # (B, seq_len, hidden_dim)
        x = x.mean(dim=1)               # 均值池化 -> (B, hidden_dim)
        return self.head(x).squeeze(-1)


# ============================================================
# 模型工厂
# ============================================================
def create_model(input_dim):
    """根据 MODEL_TYPE 创建模型: "lstm" | "transformer" """
    if MODEL_TYPE == "transformer":
        model = TransformerModel(input_dim)
    else:
        model = LSTMModel(input_dim)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {MODEL_TYPE}, 参数量: {n_params:,}")
    return model
