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


def clean_time_axis(df: pd.DataFrame) -> pd.DataFrame:
    if "t" not in df.columns:
        return df

    t = pd.to_numeric(df["t"], errors="coerce")
    df = df.copy()
    df["t"] = t

    t_np = df["t"].to_numpy(dtype=np.float64)
    keep = np.isfinite(t_np)
    df = df.loc[keep].copy()

    df = df.sort_values("t", kind="mergesort").reset_index(drop=True)

    df = df.drop_duplicates(subset=["t"], keep="last").reset_index(drop=True)
    return df


def load_wide_csv(csv_path: Path, usecols: List[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    if "t" not in df.columns:
        raise ValueError(f"'t' missing in {csv_path}")

    df = clean_time_axis(df)
    return df


def drop_all_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in df.columns if c != "t"]
    if not feat_cols:
        return df.iloc[0:0].copy()
    keep = df[feat_cols].notna().any(axis=1)
    return df.loc[keep].copy()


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

    while cur <= t_max:
        end = cur + window_sec

        l = int(np.searchsorted(t, cur, side="left"))
        r = int(np.searchsorted(t, end, side="left"))  # 左闭右开
        if r > l:
            sub = df.iloc[l:r].copy()
            valid_cells = int(sub[feat_cols].notna().sum().sum()) if feat_cols else 0
            if valid_cells >= min_valid_cells:
                patches.append((cur, end, sub))

        cur += stride_sec

    return patches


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
    X[~np.isfinite(X)] = np.nan

    mask = (~np.isnan(X)).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, t=t, X=X, mask=mask)


def infer_failure_label_from_name(flight_name: str) -> str:
    """
    根据文件名判断类别：
    - 包含 no_failure -> no_failure
    - 否则只要包含 failure -> failure
    - 否则默认按 failure 处理，避免把不明样本混进正常训练集
    """
    name = flight_name.lower()

    if "no_failure" in name:
        return "no_failure"
    if "failure" in name:
        return "failure"

    print(f"[WARN] cannot infer failure label from name: {flight_name}, fallback to 'failure'")
    return "failure"


def main():
    # ================== 你只需要改这些参数 ==================
    in_dir = Path(r".\processed\wide_flights_clean\csv")
    out_dir = Path(r".\processed\wide_flights_patches")

    window_sec = 1
    stride_sec = 1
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

    pd.Series(inter_cols).to_csv(
        out_dir / "intersection_columns.csv",
        index=False,
        header=False,
        encoding="utf-8-sig"
    )

    # 2) 逐文件裁剪 + 划 patch
    index_rows: List[Dict[str, object]] = []

    inter_csv_root = out_dir / "intersection_csv"
    patch_root = out_dir / "patch_npz"

    total_nf = 0
    total_f = 0

    for i, p in enumerate(csv_files, 1):
        flight_name = p.stem
        label = infer_failure_label_from_name(flight_name)

        df = load_wide_csv(p, usecols=inter_cols)
        df = drop_all_empty_rows(df).reset_index(drop=True)

        if df.empty:
            print(f"[WARN] empty after cleaning: {flight_name}")
            continue

        # 保存交集裁剪后的 csv，按类别分目录
        if save_intersection_csv:
            inter_path = inter_csv_root / label / f"{flight_name}.csv"
            inter_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(inter_path, index=False, encoding="utf-8-sig")

        patches = make_patches_time_window(
            df,
            window_sec=window_sec,
            stride_sec=stride_sec,
            min_valid_cells=min_valid_cells,
        )

        saved_count_this_flight = 0

        for k, (ts, te, sub) in enumerate(patches):
            out_path = patch_root / label / flight_name / f"patch_{k:05d}.npz"

            X_tmp = sub[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32).copy()
            X_tmp[~np.isfinite(X_tmp)] = np.nan
            valid_cells = int(np.isfinite(X_tmp).sum())

            if valid_cells < min_valid_cells:
                continue

            save_patch_npz(sub, feat_cols=feat_cols, out_path=out_path)
            saved_count_this_flight += 1

            index_rows.append({
                "label": label,
                "flight": flight_name,
                "patch_id": k,
                "t_start": ts,
                "t_end": te,
                "n_rows": int(sub.shape[0]),
                "valid_cells": valid_cells,
                "npz_path": str(out_path),
            })

        if label == "no_failure":
            total_nf += saved_count_this_flight
        else:
            total_f += saved_count_this_flight

        if i % 10 == 0 or i == len(csv_files):
            print(
                f"[INFO] processed {i}/{len(csv_files)} flights | "
                f"patches_no_failure={total_nf} | patches_failure={total_f}"
            )

    # 3) 保存索引
    idx_df = pd.DataFrame(index_rows)

    idx_all_path = out_dir / "patch_index_all.csv"
    idx_nf_path = out_dir / "patch_index_no_failure.csv"
    idx_f_path = out_dir / "patch_index_failure.csv"

    idx_df.to_csv(idx_all_path, index=False, encoding="utf-8-sig")

    idx_df[idx_df["label"] == "no_failure"].reset_index(drop=True).to_csv(
        idx_nf_path, index=False, encoding="utf-8-sig"
    )
    idx_df[idx_df["label"] == "failure"].reset_index(drop=True).to_csv(
        idx_f_path, index=False, encoding="utf-8-sig"
    )

    print("[OK] saved patch index all:", idx_all_path)
    print("[OK] saved patch index no_failure:", idx_nf_path)
    print("[OK] saved patch index failure:", idx_f_path)
    print("[OK] patches root:", patch_root)


if __name__ == "__main__":
    main()