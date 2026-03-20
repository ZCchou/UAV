# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


class ExpertReconstructor(nn.Module):
    """
    单个专家重构器：
        (z, meta) -> (h_hat, meta_hat)

    设计目标：
    - 保持原有主线：z -> h_hat
    - 最小改动引入窗口缺失/稀疏模式摘要 meta
    - 训练时联合重构 h 和 meta
    - 推理时同时利用 h 残差与 meta 残差
    """

    def __init__(
        self,
        d_model: int,
        meta_dim: int = 0,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.meta_dim = int(meta_dim)
        self.input_dim = int(d_model + meta_dim)

        self.backbone = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.h_head = nn.Linear(hidden_dim, d_model)
        self.meta_head = nn.Linear(hidden_dim, meta_dim) if meta_dim > 0 else None

    def _merge_input(self, x: torch.Tensor, meta: torch.Tensor = None) -> torch.Tensor:
        if self.meta_dim <= 0:
            return x

        if meta is None:
            meta = torch.zeros(
                (x.shape[0], self.meta_dim),
                dtype=x.dtype,
                device=x.device,
            )
        return torch.cat([x, meta], dim=-1)

    def forward(self, x: torch.Tensor, meta: torch.Tensor = None, return_meta: bool = False):
        feat = self.backbone(self._merge_input(x, meta))
        h_hat = self.h_head(feat)

        if self.meta_dim > 0:
            meta_hat = self.meta_head(feat)
        else:
            meta_hat = None

        if return_meta:
            return h_hat, meta_hat
        return h_hat
