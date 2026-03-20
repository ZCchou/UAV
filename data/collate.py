from typing import List, Dict
import torch
from .patch_dataset import PatchItem

def collate_patch_sequences(batch: List[List[PatchItem]]) -> Dict[str, torch.Tensor]:
    B = len(batch)
    S = max(len(seq) for seq in batch)

    Emax = 1
    for seq in batch:
        for it in seq:
            Emax = max(Emax, int(it.dt.numel()))
    Emax = min(Emax, 4096)

    dt = torch.zeros((B, S, Emax), dtype=torch.float32)
    sensor = torch.zeros((B, S, Emax), dtype=torch.long)
    value = torch.zeros((B, S, Emax), dtype=torch.float32)
    event_mask = torch.zeros((B, S, Emax), dtype=torch.bool)
    win_mask = torch.zeros((B, S), dtype=torch.bool)

    for b, seq in enumerate(batch):
        for s, it in enumerate(seq):
            win_mask[b, s] = True
            e = min(Emax, int(it.dt.numel()))
            if e == 0:
                continue
            dt[b, s, :e] = it.dt[:e]
            sensor[b, s, :e] = it.sensor[:e]
            value[b, s, :e] = it.value[:e]
            event_mask[b, s, :e] = True

    # ===== 关键修复：对所有“空窗口(events=0)”注入 dummy，避免 tokenizer attention 全 masked -> NaN =====
    events_per_win = event_mask.sum(dim=-1)   # (B,S)
    empty_all = (events_per_win == 0)         # 包括 padding 窗口

    # 1) 对“原本有效但空”的窗口，视为 padding（不参与 encoder/loss）
    no_event_valid = empty_all & win_mask
    win_mask[no_event_valid] = False

    # 2) 但 tokenizer 仍会跑所有窗口，所以 empty_all 必须全部注入 dummy event
    if empty_all.any():
        idx = empty_all.nonzero(as_tuple=False)  # (K,2)
        b_idx = idx[:, 0]
        s_idx = idx[:, 1]
        dt[b_idx, s_idx, 0] = 0.0
        sensor[b_idx, s_idx, 0] = 0
        value[b_idx, s_idx, 0] = 0.0
        event_mask[b_idx, s_idx, 0] = True
    # ============================================================================================

    return {
        "dt": dt,
        "sensor": sensor,
        "value": value,
        "event_mask": event_mask,
        "win_mask": win_mask,
    }