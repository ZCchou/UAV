import torch
import torch.nn as nn
from .tokenizer import CrossAttentionTokenizer
from .bert_encoder import BertWindowEncoder


class PhaseDiscoveryModel(nn.Module):
    def __init__(
        self,
        num_sensors: int,
        d_model: int,
        n_heads: int,
        ff_dim: int,
        num_layers: int,
        dropout: float,
        time_hidden: int,
        value_hidden: int,
        use_value_normalization: bool = True,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.tokenizer = CrossAttentionTokenizer(
            num_sensors=num_sensors,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            time_hidden=time_hidden,
            value_hidden=value_hidden,
            use_value_normalization=use_value_normalization,
            norm_eps=norm_eps,
        )
        self.encoder = BertWindowEncoder(
            d_model=d_model,
            n_heads=n_heads,
            ff_dim=ff_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.mask_token, std=0.02)

        # 预测头：z -> h_hat
        self.pred = nn.Linear(d_model, d_model)

    def set_normalization_stats(self, mean: torch.Tensor, std: torch.Tensor):
        self.tokenizer.set_value_normalization_stats(mean, std)

    def encode_windows(self, dt, sensor, value, event_mask, win_mask):
        """
        单独暴露 tokenizer + encoder，便于 expert 训练/推理阶段复用。
        return:
            h: tokenizer 输出的窗口 embedding
            z: encoder 输出的上下文 embedding
        """
        h = self.tokenizer(dt, sensor, value, event_mask)
        z = self.encoder(h, win_mask=win_mask)
        return h, z

    def forward(
        self,
        batch,
        mask_ratio: float,
        lambda_time: float = 0.1,
        lambda_space: float = 0.05,
        corr_offdiag_w: float = 0.005,
    ):
        """
        batch keys: dt,sensor,value,event_mask,win_mask
        return: loss, z, h_target, win_mask
        """
        device = next(self.parameters()).device
        dt = batch["dt"].to(device)
        sensor = batch["sensor"].to(device)
        value = batch["value"].to(device)
        event_mask = batch["event_mask"].to(device)
        win_mask = batch["win_mask"].to(device)

        # 1) window tokenizer + encoder
        h, _ = self.encode_windows(dt, sensor, value, event_mask, win_mask)

        # 2) 随机 mask 部分窗口（只 mask 有效窗口）
        B, S, D = h.shape
        rand = torch.rand((B, S), device=h.device)
        mask_win = (rand < mask_ratio) & win_mask  # True=被 mask 的窗口

        if (not mask_win.any()) and win_mask.any():
            idx = win_mask.nonzero(as_tuple=False)
            b0, s0 = int(idx[0, 0].item()), int(idx[0, 1].item())
            mask_win[b0, s0] = True

        h_in = h.clone()
        h_in[mask_win] = self.mask_token.expand(B, S, D)[mask_win]

        # 3) BERT encoder
        z = self.encoder(h_in, win_mask=win_mask)  # (B,S,d)

        # 4) 预测被 mask 的 h
        h_hat = self.pred(z)

        # ===== loss0: masked MSE =====
        if mask_win.any():
            loss_mask = torch.mean((h_hat[mask_win] - h.detach()[mask_win]) ** 2)
        else:
            loss_mask = torch.tensor(0.0, device=h.device)

        # ===== loss1: 时间一致性 =====
        if S >= 2:
            valid_pair = win_mask[:, 1:] & win_mask[:, :-1]
            if valid_pair.any():
                diff = z[:, 1:, :] - z[:, :-1, :]
                loss_time = (diff[valid_pair] ** 2).mean()
            else:
                loss_time = torch.tensor(0.0, device=h.device)
        else:
            loss_time = torch.tensor(0.0, device=h.device)

        # ===== loss2: 结构一致性 =====
        if mask_win.any():
            a = z[mask_win]          # (N,D)
            b = h.detach()[mask_win] # (N,D)

            if a.shape[0] >= 2:
                eps = 1e-6
                a = (a - a.mean(0)) / (a.std(0) + eps)
                b = (b - b.mean(0)) / (b.std(0) + eps)
                c = (a.T @ b) / a.shape[0]  # (D,D)

                on_diag = (torch.diagonal(c) - 1).pow(2).mean()
                off_diag = (c - torch.diag(torch.diagonal(c))).pow(2).mean()
                loss_space = on_diag + float(corr_offdiag_w) * off_diag
            else:
                loss_space = torch.tensor(0.0, device=h.device)
        else:
            loss_space = torch.tensor(0.0, device=h.device)

        loss = loss_mask + float(lambda_time) * loss_time + float(lambda_space) * loss_space
        return loss, z, h.detach(), win_mask
