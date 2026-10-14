"""
深度学习模型定义模块
-------------------
两种模型架构:
  1. LSTM + Attention  — 多层双向 LSTM + 注意力池化
  2. Transformer       — Transformer 编码器 + 可学习 CLS Token

所有模型针对 RTX 5090 优化，默认参数量约 15-25M。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import *


# ============================================================
# 共享组件
# ============================================================
class AttentionPooling(nn.Module):
    """注意力池化: 对时间步输出加权求和"""

    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # x: (B, seq_len, hidden_dim)
        attn_scores = self.attn(x).squeeze(-1)      # (B, seq_len)
        attn_weights = F.softmax(attn_scores, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)
        return context, attn_weights


def make_mlp_head(in_dim, hidden_dim, dropout, out_dim=1):
    """构建深层预测头"""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.LayerNorm(hidden_dim // 2),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim // 2, hidden_dim // 4),
        nn.GELU(),
        nn.Dropout(dropout * 0.5),
        nn.Linear(hidden_dim // 4, out_dim),
    )


# ============================================================
# 1. 增强 LSTM 模型 (残差连接 + 多头注意力池化 + 方向预测头)
# ============================================================
class LSTMModel(nn.Module):
    """
    残差 LSTM + 多头查询注意力池化 + 双任务预测。

    改进:
      - 堆叠单层 LSTM + 残差连接, 缓解深层梯度消失
      - 多头查询注意力池化 (Multi-Head Query Attention), 比单头加法注意力更丰富
      - 回归头 (predict label_cs) + 方向头 (predict sign(label_raw))
      - LayerNorm + GELU 激活
    """

    def __init__(self, input_dim, hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
                 dropout=DROPOUT, bidirectional=BIDIRECTIONAL):
        super().__init__()
        self.num_directions = 2 if bidirectional else 1
        lstm_out_dim = hidden_dim * self.num_directions

        # 输入投影: input_dim → hidden_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 残差投影: hidden_dim → lstm_out_dim (双向时维度翻倍)
        self.residual_proj = nn.Sequential(
            nn.Linear(hidden_dim, lstm_out_dim),
            nn.LayerNorm(lstm_out_dim),
        ) if self.num_directions > 1 else nn.Identity()

        # 堆叠单层 LSTM, 每层带 LayerNorm + Dropout + 残差连接
        self.lstm_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        self.layer_drops = nn.ModuleList()
        for _ in range(num_layers):
            self.lstm_layers.append(
                nn.LSTM(lstm_out_dim, hidden_dim, batch_first=True,
                        bidirectional=bidirectional)
            )
            self.layer_norms.append(nn.LayerNorm(lstm_out_dim))
            self.layer_drops.append(nn.Dropout(dropout))

        # 多头查询注意力池化
        self.attn_pool = nn.MultiheadAttention(
            lstm_out_dim, num_heads=min(8, lstm_out_dim // 64),
            batch_first=True, dropout=dropout,
        )
        self.attn_query = nn.Parameter(torch.randn(1, 1, lstm_out_dim) * 0.02)
        self.attn_norm = nn.LayerNorm(lstm_out_dim)

        # 回归预测头 (预测截面标准化收益率)
        self.reg_head = make_mlp_head(lstm_out_dim, hidden_dim, dropout)

        # 方向预测头 (预测涨跌二分类)
        self.dir_head = nn.Sequential(
            nn.Linear(lstm_out_dim, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 4, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for lstm in self.lstm_layers:
            for name, param in lstm.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.zeros_(param)
                    n = param.size(0)
                    param.data[n // 4: n // 2].fill_(1.0)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=nn.init.calculate_gain("relu"))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        B = x.size(0)

        # 输入投影
        x = self.input_proj(x)                       # (B, S, hidden_dim)
        x = self.residual_proj(x)                    # (B, S, lstm_out_dim)

        # 残差 LSTM 层
        for lstm, norm, drop in zip(self.lstm_layers, self.layer_norms, self.layer_drops):
            residual = x
            x, _ = lstm(x)                           # (B, S, lstm_out_dim)
            x = drop(norm(x))
            x = x + residual                         # 残差连接

        # 多头查询注意力池化
        query = self.attn_query.expand(B, -1, -1)    # (B, 1, lstm_out_dim)
        context, _ = self.attn_pool(query, x, x)     # (B, 1, lstm_out_dim)
        context = self.attn_norm(context.squeeze(1)) # (B, lstm_out_dim)

        # 双头输出
        reg_score = self.reg_head(context).squeeze(-1)  # (B,)
        dir_logit = self.dir_head(context).squeeze(-1)  # (B,)

        return reg_score, dir_logit



# ============================================================
# 2. 增强 Transformer 模型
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
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class LearnableCLSToken(nn.Module):
    """
    可学习的 CLS Token，拼接到序列开头。
    Transformer 输出后取 CLS Token 对应的隐藏状态作为序列表示。
    """

    def __init__(self, d_model):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, x):
        # x: (B, S, D)
        B = x.size(0)
        cls = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        return torch.cat([cls, x], dim=1)        # (B, S+1, D)


class TransformerModel(nn.Module):
    """
    Transformer 编码器 + 可学习 CLS Token + 双任务预测。

    结构: Input → Proj → CLS → PosEnc → Encoder×N → CLS_hidden → Reg Head + Dir Head
    """

    def __init__(self, input_dim, hidden_dim=None, num_layers=None,
                 num_heads=NUM_HEADS, dropout=DROPOUT):
        if hidden_dim is None:
            hidden_dim = HIDDEN_DIM
        if num_layers is None:
            num_layers = NUM_LAYERS
        if hidden_dim % num_heads != 0:
            num_heads = hidden_dim // 64

        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_token = LearnableCLSToken(hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim, max_len=100, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4, dropout=dropout,
            activation="gelu", batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.encoder_norm = nn.LayerNorm(hidden_dim)

        # 回归预测头
        self.reg_head = make_mlp_head(hidden_dim, hidden_dim, dropout)

        # 方向预测头
        self.dir_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.LayerNorm(hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 4, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=nn.init.calculate_gain("relu"))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        if hasattr(self, 'cls_token'):
            nn.init.normal_(self.cls_token.cls_token, mean=0.0, std=0.02)

    def forward(self, x):
        x = self.input_proj(x)                    # (B, S, D)
        x = self.cls_token(x)                     # (B, S+1, D)
        x = self.pos_encoder(x)
        x = self.encoder(x)                       # (B, S+1, D)
        x = self.encoder_norm(x)
        cls_out = x[:, 0, :]                      # CLS token hidden state

        reg_score = self.reg_head(cls_out).squeeze(-1)  # (B,)
        dir_logit = self.dir_head(cls_out).squeeze(-1)  # (B,)

        return reg_score, dir_logit


# ============================================================
# 模型工厂
# ============================================================
def create_model(input_dim, model_type=None):
    """根据 model_type 创建模型: "lstm" | "transformer" """
    if model_type is None:
        model_type = MODEL_TYPE
    if model_type == "transformer":
        model = TransformerModel(input_dim)
    else:
        model = LSTMModel(input_dim)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[model] {model_type}, 参数量: {n_params:,}")
    return model
