from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

@dataclass
class PatchItem:
    flight: str
    patch_id: int
    t_start: float
    t_end: float
    # 事件流（不规则）
    dt: torch.Tensor         # (E,)
    sensor: torch.Tensor     # (E,)
    value: torch.Tensor      # (E,)

class PatchSequenceDataset(Dataset):
    """
    以“flight”为单位组织 patch 序列，然后在 __getitem__ 里采样一段长度 seq_len 的窗口序列。
    每个窗口再转成事件流给 tokenizer。
    """
    def __init__(
        self,
        patch_index_csv: Path,
        seq_len: int,
        max_events_per_patch: int,
    ):
        self.df = pd.read_csv(patch_index_csv, low_memory=False)
        required = {"flight", "patch_id", "t_start", "t_end", "npz_path"}
        miss = required - set(self.df.columns)
        if miss:
            raise ValueError(f"patch_index.csv missing columns: {miss}")

        # 每个 flight 按 t_start 排序
        self.groups: Dict[str, pd.DataFrame] = {}
        for flight, g in self.df.groupby("flight"):
            g = g.sort_values("t_start", kind="mergesort").reset_index(drop=True)
            self.groups[flight] = g

        self.flights = sorted(self.groups.keys())
        self.seq_len = seq_len
        self.max_events_per_patch = max_events_per_patch

    def __len__(self):
        return len(self.flights)

    def _load_npz_events(self, npz_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        npz 里有：t (L,), X (L,D), mask (L,D)
        这里转成事件：对所有 mask==1 的位置展开成 (dt, sensor_id, value)
        """
        data = np.load(npz_path)
        t = data["t"].astype(np.float32)          # (L,)
        X = data["X"].astype(np.float32)          # (L,D)
        M = data["mask"].astype(np.uint8)         # (L,D)

        # 展开事件索引
        idx_l, idx_d = np.where(M == 1)
        if idx_l.size == 0:
            return np.zeros((0,), np.float32), np.zeros((0,), np.int64), np.zeros((0,), np.float32)

        dt = t[idx_l] - float(t[0])               # 相对到窗口起点
        sensor = idx_d.astype(np.int64)
        value = X[idx_l, idx_d].astype(np.float32)

        # 若事件太多：随机下采样（否则某些窗口会很大）
        E = dt.shape[0]
        if E > self.max_events_per_patch:
            sel = np.random.choice(E, self.max_events_per_patch, replace=False)
            dt, sensor, value = dt[sel], sensor[sel], value[sel]

        # 按 dt 排序（保证严格时间顺序）
        order = np.argsort(dt, kind="mergesort")
        return dt[order], sensor[order], value[order]

    def __getitem__(self, idx: int):
        flight = self.flights[idx]
        g = self.groups[flight]
        n = len(g)

        # 如果该 flight 的 patch 数不足 seq_len，则用末尾对齐+padding（交给 collate 处理）
        if n <= self.seq_len:
            start = 0
        else:
            start = np.random.randint(0, n - self.seq_len + 1)

        seg = g.iloc[start:start + self.seq_len]

        items: List[PatchItem] = []
        for _, r in seg.iterrows():
            dt, sensor, value = self._load_npz_events(str(r["npz_path"]))
            items.append(
                PatchItem(
                    flight=str(r["flight"]),
                    patch_id=int(r["patch_id"]),
                    t_start=float(r["t_start"]),
                    t_end=float(r["t_end"]),
                    dt=torch.from_numpy(dt),
                    sensor=torch.from_numpy(sensor),
                    value=torch.from_numpy(value),
                )
            )
        return items