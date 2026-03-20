import math
import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B,S,D)
        return: (1,S,D)
        """
        _, S, D = x.shape
        device = x.device
        dtype = x.dtype

        position = torch.arange(S, device=device, dtype=dtype).unsqueeze(1)  # (S,1)
        div_term = torch.exp(
            torch.arange(0, D, 2, device=device, dtype=dtype) * (-math.log(10000.0) / D)
        )  # (D/2,)

        pe = torch.zeros(S, D, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1,S,D)


class BertWindowEncoder(nn.Module):
    """
    BERT 风格 Encoder：对窗口 token 序列 (B,S,d) 做双向 self-attn
    """
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, num_layers: int, dropout: float):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model)
        self.in_dropout = nn.Dropout(dropout)
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, win_mask: torch.Tensor) -> torch.Tensor:
        """
        x: (B,S,d)
        win_mask: (B,S) bool, True=有效窗口
        """
        x = x + self.pos_enc(x)
        x = self.in_dropout(x)

        src_key_padding_mask = ~win_mask  # True=padding
        z = self.enc(x, src_key_padding_mask=src_key_padding_mask)
        return self.ln(z)