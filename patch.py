# -*- coding: utf-8 -*-
import os
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd


def list_csv_files(in_dir: Path) -> List[Path]:
    return sorted([p for p in in_dir.glob("*.csv") if p.is_file()])


def read_columns_only(csv_path: Path) -> List[str]:
    df_head = pd.read_csv(csv_path, nrows=0)
    return list(df_head.columns.astype(str))


def compute_intersection_columns(csv_files: List[Path], must_have: List[str] = ["t"]) -> List[str]:
    if not csv_files:
        raise FileNotFoundError("No CSV files found.")

    cols0 = set(read_columns_only(csv_files[0]))
    inter = cols0
    for p in csv_files[1:]:
        inter = inter.intersection(set(read_columns_only(p)))

    for c in must_have:
        if c not in inter:
            raise ValueError(f"Required column '{c}' not found in intersection.")

    inter_list = ["t"] + sorted([c for c in inter if c != "t"])
    return inter_list


# ===== [新增] 清理时间列：去掉非有限 t、去重、保证递增 =====
def clean_time_axis(df: pd.DataFrame) -> pd.DataFrame:
    if "t" not in df.columns:
        return df

    # 强制 t 为数值
    t = pd.to_numeric(df["t"], errors="coerce")
    df = df.copy()
    df["t"] = t

    # 去掉 t 为 NaN/Inf 的行
    t_np = df["t"].to_numpy(dtype=np.float64)
    keep = np.isfinite(t_np)
    df = df.loc[keep].copy()

    # 排序
    df = df.sort_values("t", kind="mergesort").reset_index(drop=True)

    # 去重：同一 t 保留最后一行（你也可改成 first/mean）
    # 注意：不插值、不重采样，只处理重复
    df = df.drop_duplicates(subset=["t"], keep="last").reset_index(drop=True)
    return df


def load_wide_csv(csv_path: Path, usecols: List[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    if "t" not in df.columns:
        raise ValueError(f"'t' missing in {csv_path}")

    # ===== [修改] 先清理 t，再排序/去重 =====
    df = clean_time_axis(df)
    return df


def drop_all_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in df.columns if c != "t"]
    if not feat_cols:
        return df.iloc[0:0].copy()
    keep = df[feat_cols].notna().any(axis=1)
    return df.loc[keep].copy()


# ===== [修改] 用 searchsorted 提速 + 过滤依据用“清洗后有效单元格” =====
def make_patches_time_window(
    df: pd.DataFrame,
    window_sec: float,
    stride_sec: float,
    min_valid_cells: int = 1,
) -> List[Tuple[float, float, pd.DataFrame]]:
    """
    返回 patch 列表：[(t_start, t_end, patch_df), ...]
    - 固定时长窗口滑动
    - 不插值；按原始时间戳筛行
    - 如果 patch 里除 t 外有效单元格数量 < min_valid_cells，则丢弃
    """
    t = df["t"].to_numpy(dtype=np.float64)
    if len(t) == 0:
        return []

    t_min = float(t[0])
    t_max = float(t[-1])

    feat_cols = [c for c in df.columns if c != "t"]

    patches = []
    cur = t_min

    # searchsorted 需要 t 单调递增（clean_time_axis 已保证）
    while cur <= t_max:
        end = cur + window_sec

        l = int(np.searchsorted(t, cur, side="left"))
        r = int(np.searchsorted(t, end, side="left"))  # 左闭右开
        if r > l:
            sub = df.iloc[l:r].copy()
            # 这里不要在窗口外做任何插值/填充
            valid_cells = int(sub[feat_cols].notna().sum().sum()) if feat_cols else 0
            if valid_cells >= min_valid_cells:
                patches.append((cur, end, sub))

        cur += stride_sec

    return patches


# ===== [关键修改] 保存 patch 前：Inf/-Inf -> NaN，再生成 mask =====
def save_patch_npz(
    patch_df: pd.DataFrame,
    feat_cols: List[str],
    out_path: Path,
):
    """
    保存为 npz：
      - t: (L,)
      - X: (L, D) float32, NaN 保留
      - mask: (L, D) uint8 (1=有值,0=缺失)
    """
    t = patch_df["t"].to_numpy(dtype=np.float32)

    X = patch_df[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32).copy()

    # ===== 必做：把 Inf/-Inf 当成缺失，否则训练很容易 loss=nan =====
    X[~np.isfinite(X)] = np.nan

    mask = (~np.isnan(X)).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, t=t, X=X, mask=mask)


def main():
    # ================== 你只需要改这些参数 ==================
    in_dir = Path(r".\processed\wide_flights_clean\csv")
    out_dir = Path(r".\processed\wide_flights_patches_no_split")

    window_sec = 1
    stride_sec = 1

    # 过滤阈值：patch 内至少有多少个“非空单元格”才保存
    # 注：这里的“非空”已经把 Inf 当空处理了（更稳）
    min_valid_cells = 100

    save_intersection_csv = True
    # =======================================================

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_files = list_csv_files(in_dir)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files in {in_dir}")

    # 1) 交集维度
    inter_cols = compute_intersection_columns(csv_files, must_have=["t"])
    feat_cols = [c for c in inter_cols if c != "t"]
    print(f"[INFO] files={len(csv_files)} | intersection dims (excluding t)={len(feat_cols)}")

    pd.Series(inter_cols).to_csv(out_dir / "intersection_columns.csv", index=False, header=False, encoding="utf-8-sig")

    # 2) 逐文件裁剪 + 划 patch
    index_rows: List[Dict[str, object]] = []

    inter_csv_dir = out_dir / "intersection_csv"
    patch_dir = out_dir / "patch_npz"

    for i, p in enumerate(csv_files, 1):
        flight_name = p.stem
        df = load_wide_csv(p, usecols=inter_cols)

        # ===== 强化顺序：交集裁剪后 -> 再删全空行 =====
        df = drop_all_empty_rows(df).reset_index(drop=True)

        if save_intersection_csv:
            inter_path = inter_csv_dir / f"{flight_name}.csv"
            inter_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(inter_path, index=False, encoding="utf-8-sig")

        patches = make_patches_time_window(
            df,
            window_sec=window_sec,
            stride_sec=stride_sec,
            min_valid_cells=min_valid_cells,
        )

        # 保存 patches
        for k, (ts, te, sub) in enumerate(patches):
            out_path = patch_dir / flight_name / f"patch_{k:05d}.npz"

            # ===== 这里统计 valid_cells 也要按“Inf视为缺失”的口径 =====
            X_tmp = sub[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32).copy()
            X_tmp[~np.isfinite(X_tmp)] = np.nan
            valid_cells = int(np.isfinite(X_tmp).sum())

            # 如果交集后这个 patch 实际上又空了，就别保存（兜底）
            if valid_cells < min_valid_cells:
                continue

            save_patch_npz(sub, feat_cols=feat_cols, out_path=out_path)
            index_rows.append({
                "flight": flight_name,
                "patch_id": k,
                "t_start": ts,
                "t_end": te,
                "n_rows": int(sub.shape[0]),
                "valid_cells": valid_cells,
                "npz_path": str(out_path),
            })

        if i % 10 == 0 or i == len(csv_files):
            print(f"[INFO] processed {i}/{len(csv_files)} flights, patches_so_far={len(index_rows)}")

    # 3) 保存索引
    idx_df = pd.DataFrame(index_rows)
    idx_path = out_dir / "patch_index.csv"
    idx_df.to_csv(idx_path, index=False, encoding="utf-8-sig")
    print("[OK] saved patch index:", idx_path)
    print("[OK] patches dir:", patch_dir)


if __name__ == "__main__":
    main()