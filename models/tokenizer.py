import torch
import torch.nn as nn
from .time_encoding import TimeMLPEncoding


class CrossAttentionTokenizer(nn.Module):
    """
    输入：每个窗口的不规则事件流 (dt, sensor_id, value) + event_mask
    输出：每个窗口一个 token h (B,S,d_model)
    """
    def __init__(
        self,
        num_sensors: int,
        d_model: int,
        n_heads: int,
        dropout: float,
        time_hidden: int,
        value_hidden: int,
        use_value_normalization: bool = True,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_sensors = num_sensors
        self.use_value_normalization = use_value_normalization
        self.norm_eps = float(norm_eps)

        self.sensor_emb = nn.Embedding(num_sensors, d_model)
        self.time_enc = TimeMLPEncoding(d_model=d_model, hidden=time_hidden)

        # value -> d_model
        self.value_proj = nn.Sequential(
            nn.Linear(1, value_hidden),
            nn.ReLU(),
            nn.Linear(value_hidden, d_model),
        )

        # 单窗口单 query（可学习）
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # 按传感器的 value 标准化统计量
        self.register_buffer("value_mean", torch.zeros(num_sensors, dtype=torch.float32))
        self.register_buffer("value_std", torch.ones(num_sensors, dtype=torch.float32))

    def set_value_normalization_stats(self, mean: torch.Tensor, std: torch.Tensor):
        """
        mean/std: shape = (num_sensors,)
        """
        mean = mean.detach().float().view(-1)
        std = std.detach().float().view(-1)

        if mean.numel() != self.num_sensors or std.numel() != self.num_sensors:
            raise ValueError(
                f"Normalization stats shape mismatch: "
                f"expect {self.num_sensors}, got mean={mean.numel()}, std={std.numel()}"
            )

        std = torch.clamp(std, min=self.norm_eps)
        self.value_mean.copy_(mean)
        self.value_std.copy_(std)

    def _normalize_value(self, sensor_: torch.Tensor, value_: torch.Tensor) -> torch.Tensor:
        """
        sensor_: (BS,E)
        value_:  (BS,E)
        """
        if not self.use_value_normalization:
            return value_

        mean = self.value_mean[sensor_]
        std = self.value_std[sensor_]
        std = torch.clamp(std, min=self.norm_eps)
        return (value_ - mean) / std

    def forward(self, dt, sensor, value, event_mask):
        """
        dt/value: (B,S,E) float
        sensor: (B,S,E) long
        event_mask: (B,S,E) bool, True=有效事件
        """
        B, S, E = dt.shape
        BS = B * S

        # reshape -> (BS,E)
        dt_ = dt.reshape(BS, E)
        sensor_ = sensor.reshape(BS, E)
        value_ = value.reshape(BS, E)
        mask_ = event_mask.reshape(BS, E)  # True=valid

        # 只对有效事件做标准化，padding 位置后续会被 mask 掉
        value_norm = self._normalize_value(sensor_, value_)

        # K/V embedding: sensor + time + value
        k = self.sensor_emb(sensor_) + self.time_enc(dt_) + self.value_proj(value_norm.unsqueeze(-1))
        v = self.sensor_emb(sensor_) + self.value_proj(value_norm.unsqueeze(-1))

        # query: (BS,1,d)
        q = self.query.expand(BS, 1, self.d_model)

        # key_padding_mask: True=需要被mask掉（无效事件）
        key_padding_mask = ~mask_
        out, _ = self.attn(q, k, v, key_padding_mask=key_padding_mask)  # (BS,1,d)
        out = self.ln(q + self.dropout(out))
        h = out.reshape(B, S, self.d_model)
        return h