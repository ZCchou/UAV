# -*- coding: utf-8 -*-
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


# =========================================================
# 路径配置：直接改这里即可
# =========================================================
INPUT_DIR = Path(r"./processed/wide_flights")
OUTPUT_DIR = Path(r"./processed/wide_flights_failure_labels")

# 是否递归扫描子目录
RECURSIVE = False

# 时间列名
TIME_COL = "t"

# 异常标签列关键词
FAILURE_KEYWORD = "failure_status"


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def list_csv_files(in_dir: Path, recursive: bool = False) -> List[Path]:
    if recursive:
        return sorted([p for p in in_dir.rglob("*.csv") if p.is_file()])
    return sorted([p for p in in_dir.glob("*.csv") if p.is_file()])


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


def find_failure_columns(df: pd.DataFrame, keyword: str = FAILURE_KEYWORD) -> List[str]:
    kw = keyword.lower()
    return [c for c in df.columns if kw in str(c).lower()]


def series_to_anchor_label(s: pd.Series) -> np.ndarray:
    """
    把单个 failure_status 列转成异常锚点：
    - 空值 -> 0
    - 数值且 != 0 -> 1
    - 非空字符串且不是 0/nan/none/null -> 1
    """
    is_na = s.isna().to_numpy()

    s_num = pd.to_numeric(s, errors="coerce")
    num = s_num.to_numpy(dtype=np.float64)

    out = np.zeros(len(s), dtype=np.uint8)

    # 数值且非0
    numeric_nonzero = np.isfinite(num) & (num != 0)
    out[numeric_nonzero] = 1

    # 非数值但非空字符串
    s_str = s.astype(str).str.strip().str.lower().to_numpy()
    non_numeric_nonempty = (
        (~is_na)
        & (~np.isfinite(num))
        & (s_str != "")
        & (s_str != "0")
        & (s_str != "nan")
        & (s_str != "none")
        & (s_str != "null")
    )
    out[non_numeric_nonempty] = 1

    return out


def merge_failure_columns_to_anchor(df: pd.DataFrame, failure_cols: List[str]) -> np.ndarray:
    """
    多个 failure_status 列合并成单条异常锚点序列：
    只要任意一列该时刻为异常锚点，则记为 1
    """
    n = len(df)
    anchor = np.zeros(n, dtype=np.uint8)
    for c in failure_cols:
        anchor = np.maximum(anchor, series_to_anchor_label(df[c]))
    return anchor


def fill_from_first_anomaly_to_end(anchor: np.ndarray) -> np.ndarray:
    """
    从第一个异常点开始，到文件结尾全部标为 1。
    """
    y = np.zeros_like(anchor, dtype=np.uint8)
    pos = np.flatnonzero(anchor == 1)

    if len(pos) == 0:
        return y

    first_idx = int(pos[0])
    y[first_idx:] = 1
    return y


def process_one_file(
    csv_path: Path,
    out_dir: Path,
    time_col: str = TIME_COL,
    failure_keyword: str = FAILURE_KEYWORD,
):
    df = pd.read_csv(csv_path)
    df = clean_columns(df)

    if time_col not in df.columns:
        raise ValueError(f"{csv_path.name} 缺少时间列: {time_col}")

    failure_cols = find_failure_columns(df, keyword=failure_keyword)

    if len(failure_cols) == 0:
        anomaly_label = np.zeros(len(df), dtype=np.uint8)
    else:
        anchor = merge_failure_columns_to_anchor(df, failure_cols)
        anomaly_label = fill_from_first_anomaly_to_end(anchor)

    out_df = pd.DataFrame({
        time_col: df[time_col],
        "anomaly_label": anomaly_label.astype(np.uint8),
    })

    out_path = out_dir / csv_path.name
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(
        f"[OK] {csv_path.name} | "
        f"failure_cols={len(failure_cols)} | "
        f"anomaly_points={int(anomaly_label.sum())} | "
        f"saved={out_path}"
    )


def main():
    ensure_dir(OUTPUT_DIR)

    csv_files = list_csv_files(INPUT_DIR, recursive=RECURSIVE)
    if not csv_files:
        raise FileNotFoundError(f"在 {INPUT_DIR} 下没有找到 CSV 文件。")

    print(f"[INFO] total csv files = {len(csv_files)}")
    print(f"[INFO] input dir  = {INPUT_DIR}")
    print(f"[INFO] output dir = {OUTPUT_DIR}")

    for csv_path in csv_files:
        try:
            process_one_file(
                csv_path=csv_path,
                out_dir=OUTPUT_DIR,
                time_col=TIME_COL,
                failure_keyword=FAILURE_KEYWORD,
            )
        except Exception as e:
            print(f"[FAIL] {csv_path.name}: {e}")


if __name__ == "__main__":
    main()