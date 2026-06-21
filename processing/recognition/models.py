# -*- coding: utf-8 -*-
"""Models for 6-class gait-phase recognition (POF + IMU).

This is the cross-LSTM algorithm (Niu 2025) **adapted from regression to
classification**. The original code lives in ``reference_cross_lstm/`` (it
predicts a joint moment from IMU+sEMG). Here:
- the two modalities are POF and IMU instead of IMU and sEMG;
- the head outputs 6 class logits (CrossEntropyLoss) instead of 1 regression value;
- the cross-attention is made **symmetric** (POF<->IMU) so the network can model
  the stance/swing complementarity that is this paper's core claim.

Four models are provided so the headline ablation
``POF-only vs IMU-only vs Fusion`` can be run from one place:
- ``POFOnlyLSTM``   : LSTM on POF only
- ``IMUOnlyLSTM``   : LSTM on IMU only
- ``CrossAttnLSTM`` : symmetric cross-attention fusion + LSTM  (main model)
- ``ConcatLSTM``    : naive concat fusion (fusion baseline w/o attention)

Input convention (matches dataset.py windows):
    pof : (B, T, Cp)   Cp = 3
    imu : (B, T, Ci)   Ci = 12 (both legs) or 6 (ipsi-only)
"""
import torch
import torch.nn as nn


class CrossAttention(nn.Module):
    """Multi-head cross-attention: Query from one modality, Key/Value from the other.

    Ported verbatim (structure-wise) from reference_cross_lstm/cross.py, kept
    generic so it can be used in either direction.
    """

    def __init__(self, q_dim, hidden_dim, kv_dim, num_heads=1, dropout_rate=0.0):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.query_layer = nn.Linear(q_dim, hidden_dim)
        self.key_layer = nn.Linear(kv_dim, hidden_dim)
        self.value_layer = nn.Linear(kv_dim, hidden_dim)
        self.out_layer = nn.Linear(hidden_dim, q_dim)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.multihead_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads,
            dropout=dropout_rate, bias=False, batch_first=True)
        self.activation = nn.ReLU()
        self.norm = nn.LayerNorm(q_dim)

    def forward(self, query, key, value, need_weights=False):
        residual = query
        q = self.query_layer(query)
        k = self.key_layer(key)
        v = self.value_layer(value)
        attn_output, attn_w = self.multihead_attention(
            q, k, v, need_weights=need_weights, average_attn_weights=True)
        out = self.dropout(attn_output)
        out = self.activation(self.out_layer(out))
        out = self.norm(out + residual)          # residual + layer-norm
        return (out, attn_w) if need_weights else out


class _LSTMHead(nn.Module):
    """Shared two-layer LSTM + FC classification head."""

    def __init__(self, in_dim, hidden_dim, num_layers, n_classes, dropout_rate):
        super().__init__()
        self.lstm1 = nn.LSTM(in_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 64)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.output = nn.Linear(64, n_classes)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out, _ = self.lstm2(out[:, -1, :].unsqueeze(1))
        h = torch.tanh(self.fc(out[:, -1, :]))
        return self.output(self.dropout(h))      # logits (B, n_classes)


class POFOnlyLSTM(nn.Module):
    def __init__(self, pof_dim, imu_dim, hidden_dim=50, num_layers=2,
                 n_classes=6, dropout_rate=0.4):
        super().__init__()
        self.head = _LSTMHead(pof_dim, hidden_dim, num_layers, n_classes, dropout_rate)

    def forward(self, pof, imu):
        return self.head(pof)


class IMUOnlyLSTM(nn.Module):
    def __init__(self, pof_dim, imu_dim, hidden_dim=50, num_layers=2,
                 n_classes=6, dropout_rate=0.4):
        super().__init__()
        self.head = _LSTMHead(imu_dim, hidden_dim, num_layers, n_classes, dropout_rate)

    def forward(self, pof, imu):
        return self.head(imu)


class ConcatLSTM(nn.Module):
    """Fusion WITHOUT attention: just concatenate the two streams (ablation)."""

    def __init__(self, pof_dim, imu_dim, hidden_dim=50, num_layers=2,
                 n_classes=6, dropout_rate=0.4):
        super().__init__()
        self.head = _LSTMHead(pof_dim + imu_dim, hidden_dim, num_layers,
                              n_classes, dropout_rate)

    def forward(self, pof, imu):
        return self.head(torch.cat([pof, imu], dim=2))


class CrossAttnLSTM(nn.Module):
    """Main model: symmetric POF<->IMU cross-attention fusion + LSTM classifier."""

    def __init__(self, pof_dim, imu_dim, hidden_dim=50, num_layers=2,
                 n_classes=6, dropout_rate=0.4, attn_hidden=32, symmetric=True):
        super().__init__()
        self.symmetric = symmetric
        # POF attends to IMU
        self.attn_pof = CrossAttention(pof_dim, attn_hidden, imu_dim)
        if symmetric:
            # IMU attends to POF
            self.attn_imu = CrossAttention(imu_dim, attn_hidden, pof_dim)
            fused_dim = pof_dim + imu_dim
        else:
            fused_dim = pof_dim + imu_dim
        self.head = _LSTMHead(fused_dim, hidden_dim, num_layers, n_classes, dropout_rate)

    def forward(self, pof, imu, return_attn=False):
        if return_attn:
            pof_enh, w_p = self.attn_pof(pof, imu, imu, need_weights=True)
        else:
            pof_enh = self.attn_pof(pof, imu, imu)
        if self.symmetric:
            imu_enh = self.attn_imu(imu, pof, pof)
            fused = torch.cat([pof_enh, imu_enh], dim=2)
        else:
            fused = torch.cat([pof_enh, imu], dim=2)
        logits = self.head(fused)
        return (logits, w_p) if return_attn else logits


MODELS = {
    "pof_only": POFOnlyLSTM,
    "imu_only": IMUOnlyLSTM,
    "concat": ConcatLSTM,
    "cross_attn": CrossAttnLSTM,
}


def build_model(name, pof_dim, imu_dim, **kw):
    if name not in MODELS:
        raise KeyError(f"unknown model '{name}', choose from {list(MODELS)}")
    return MODELS[name](pof_dim, imu_dim, **kw)
