# -*- coding: utf-8 -*-
"""
merge_flight_wide_no_interp.py

目标：
  每条 flight（一个文件夹） => 输出一个宽表 CSV（多维）
  - 时间轴对齐：取所有传感器时间戳的并集（union）
  - 严格按时间排序
  - 不插值、不重采样（采样率不同 => 缺失处为 NaN）
  - 时间戳间隔可以不一致（不规则时间轴）

输出：
  out_dir/wide_flights/{flight_id}.csv
  columns: t, <feature1>, <feature2>, ...
  其中 feature 命名为 "{csv_type}:{column_name}"
"""

import argparse
from pathlib import Path
from typing import Optional, List, Dict, Tuple, Set

import pandas as pd


# -----------------------------
# 1) 解析文件名 -> flight_id / csv_type
# -----------------------------
def parse_flight_and_type(csv_path: Path) -> Tuple[str, str]:
    flight_id = csv_path.parent.name
    stem = csv_path.stem  # without .csv

    prefix = flight_id + "-"
    if stem.startswith(prefix):
        csv_type = stem[len(prefix):]
    else:
        # fallback
        parts = stem.split("-")
        csv_type = parts[-1] if len(parts) >= 2 else stem

    return flight_id, csv_type


# -----------------------------
# 2) 时间列识别与转秒
# -----------------------------
TIME_COL_CANDIDATES = [
    "%time",  # ALFA常见
    "timestamp", "time", "t", "sec", "secs",
    "ros_time", "rostime",
    "stamp", "header.stamp", "header.stamp.secs", "header.stamp.nsecs",
    "header_stamp", "header_stamp_secs", "header_stamp_nsecs",
]

def guess_time_col(columns: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in columns}
    for cand in TIME_COL_CANDIDATES:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    for key in ["timestamp", "time", "stamp"]:
        for c in columns:
            if key in c.lower():
                return c
    return None


def to_numeric_seconds(s: pd.Series) -> Optional[pd.Series]:
    """把时间列转成数值秒（float）。支持 s/ms/us/ns 量级判断 + datetime。"""
    if s is None or s.empty:
        return None

    sn = pd.to_numeric(s, errors="coerce")
    valid = sn.dropna()
    if len(valid) >= max(10, int(0.1 * len(s))):
        med = float(valid.median())
        if med > 1e17:      # ns
            sn = sn / 1e9
        elif med > 1e14:    # us
            sn = sn / 1e6
        elif med > 1e11:    # ms
            sn = sn / 1e3
        return sn.astype("float64")

    try:
        dt = pd.to_datetime(s, errors="coerce", utc=True)
        valid_dt = dt.dropna()
        if len(valid_dt) >= max(10, int(0.1 * len(s))):
            out = pd.Series(index=s.index, dtype="float64")
            out.loc[valid_dt.index] = valid_dt.view("int64") / 1e9
            return out
    except Exception:
        pass

    return None


def safe_read_csv(csv_path: Path) -> Optional[pd.DataFrame]:
    try:
        return pd.read_csv(csv_path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(csv_path, low_memory=False, encoding="latin1")
    except Exception:
        return None


# -----------------------------
# 3) 选择特征列（宽表列）
# -----------------------------
def pick_feature_columns(df: pd.DataFrame, time_col: str) -> List[str]:
    """
    选择并入宽表的列：
      - 排除 time_col
      - 排除明显元数据/字符串列
      - 只保留可转数值且不全为空的列
    """
    candidates = []
    for c in df.columns.astype(str).tolist():
        if c == time_col:
            continue
        cl = c.lower()
        if any(k in cl for k in ["header", "frame_id", "serial_number", "location"]):
            continue
        candidates.append(c)

    keep = []
    for c in candidates:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().any():
            keep.append(c)
    return keep


# -----------------------------
# 4) 合并一个 flight => 宽表（union 时间轴，不插值）
# -----------------------------
DEFAULT_EXCLUDE_TYPES = {
    "mavlink-from",                 # 常见解析错误
    "diagnostics",                  # 高维 key/value，第一版先不并入
    "emergency_responder-traj_file" # 常见无有效时序
}

def build_wide_table_for_one_csv(
    csv_path: Path,
    csv_type: str,
    min_rows: int = 2
) -> Optional[pd.DataFrame]:
    """
    从单个原始 CSV 构造一个以绝对时间秒为索引的“宽表块”：
      index: t_abs_sec
      columns: {csv_type}:{col}
    不插值，只保留原始采样点。
    """
    df = safe_read_csv(csv_path)
    if df is None or df.empty or df.shape[0] < min_rows:
        return None

    cols = list(df.columns.astype(str))
    time_col = guess_time_col(cols)
    if time_col is None:
        return None

    tsec = to_numeric_seconds(df[time_col])
    if tsec is None:
        return None

    feat_cols = pick_feature_columns(df, time_col=time_col)
    if not feat_cols:
        return None

    sub = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    sub.insert(0, "t_abs", tsec)

    # 去掉无时间行
    sub = sub.dropna(subset=["t_abs"])
    if sub.empty:
        return None

    # 处理同一时间戳重复行：按时间聚合（取最后一个非空）
    # 说明：不改变时间轴，不插值，只是解决重复冲突
    sub = sub.sort_values("t_abs", kind="mergesort")

    agg_dict = {}
    for c in sub.columns:
        if c == "t_abs":
            continue
        if str(c).startswith("failure_status"):
            # 只要同一时间戳内出现过非零，就保留异常
            agg_dict[c] = lambda s: pd.to_numeric(s, errors="coerce").max(skipna=True)
        else:
            # 其他列仍保留最后一个非空值
            agg_dict[c] = "last"

    sub = sub.groupby("t_abs", as_index=True).agg(agg_dict)

    # 给列加前缀，防止不同文件同名列冲突
    sub.columns = [f"{csv_type}:{c}" for c in sub.columns]
    sub.index.name = "t_abs"
    return sub


def merge_one_flight_to_wide_csv(
    flight_id: str,
    csv_paths: List[Path],
    out_csv_path: Path,
    exclude_types: Optional[Set[str]] = None,
    include_types: Optional[Set[str]] = None,
    min_rows: int = 2,
) -> Dict[str, object]:
    """
    合并一个 flight 文件夹下多个 CSV 为一个宽表 CSV：
      - 时间轴：所有子表 index 的并集（outer join）
      - 排序：按时间升序
      - 不插值/不重采样：缺失为 NaN
      - 最终输出 t(相对时间) + 多维列
    """
    exclude_types = exclude_types or set(DEFAULT_EXCLUDE_TYPES)

    blocks = []
    used, skipped = 0, 0

    for p in csv_paths:
        fid, csv_type = parse_flight_and_type(p)
        if fid != flight_id:
            continue

        if include_types is not None and csv_type not in include_types:
            skipped += 1
            continue
        if csv_type in exclude_types:
            skipped += 1
            continue

        blk = build_wide_table_for_one_csv(p, csv_type=csv_type, min_rows=min_rows)
        if blk is None or blk.empty:
            skipped += 1
            continue

        blocks.append(blk)
        used += 1

    if not blocks:
        return {
            "flight_id": flight_id,
            "ok": False,
            "reason": "no_valid_csv_after_filtering",
            "files_used": used,
            "files_skipped": skipped,
            "out_csv": str(out_csv_path),
        }

    # outer join：时间轴并集（关键：这就是“对齐到同一时间轴”，但不做网格化/插值）
    wide = pd.concat(blocks, axis=1, join="outer", copy=False)

    # 按时间排序（严格时间顺序）
    wide = wide.sort_index(kind="mergesort")

    # flight 内相对时间：t = t_abs - t0
    t0 = float(wide.index.min())
    wide.insert(0, "t", wide.index.astype("float64") - t0)

    # 写出
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    wide.reset_index(drop=True).to_csv(out_csv_path, index=False, encoding="utf-8-sig")

    return {
        "flight_id": flight_id,
        "ok": True,
        "files_used": used,
        "files_skipped": skipped,
        "n_rows_timeline": int(wide.shape[0]),
        "n_features": int(wide.shape[1] - 1),  # 不算 t
        "duration_sec": float(wide["t"].max()) if wide.shape[0] else 0.0,
        "out_csv": str(out_csv_path),
    }


def find_all_csv(root_dir: Path) -> List[Path]:
    return [p for p in root_dir.rglob("*.csv") if p.is_file()]


def merge_all_flights_to_wide(
    root_dir: Path,
    out_dir: Path,
    exclude_types: Optional[Set[str]] = None,
    include_types: Optional[Set[str]] = None,
    min_rows: int = 2,
) -> pd.DataFrame:
    csv_files = find_all_csv(root_dir)

    flights: Dict[str, List[Path]] = {}
    for p in csv_files:
        fid, _ = parse_flight_and_type(p)
        flights.setdefault(fid, []).append(p)

    wide_dir = out_dir / "wide_flights"
    wide_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i, (fid, paths) in enumerate(sorted(flights.items()), 1):
        out_csv = wide_dir / f"{fid}.csv"
        res = merge_one_flight_to_wide_csv(
            flight_id=fid,
            csv_paths=paths,
            out_csv_path=out_csv,
            exclude_types=exclude_types,
            include_types=include_types,
            min_rows=min_rows,
        )
        results.append(res)
        if i % 20 == 0:
            print(f"[INFO] merged {i}/{len(flights)} flights")

    report = pd.DataFrame(results)
    report_path = out_dir / "wide_merge_report.csv"
    report.to_csv(report_path, index=False, encoding="utf-8-sig")
    print(f"[OK] wide merge report: {report_path}")
    print(f"[OK] wide flight csv dir: {wide_dir}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True, help="ALFA processed root directory (contains flight folders).")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory.")
    parser.add_argument("--exclude_types", type=str,
                        default="mavlink-from,diagnostics,emergency_responder-traj_file",
                        help="Comma-separated csv_type to exclude.")
    parser.add_argument("--include_types", type=str, default="",
                        help="Optional csv_type whitelist (comma-separated). Empty means include all except excluded.")
    parser.add_argument("--min_rows", type=int, default=2, help="Skip source CSVs with fewer than this many rows.")
    args = parser.parse_args()

    root_dir = Path(args.root_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    exclude_types = set([x.strip() for x in args.exclude_types.split(",") if x.strip()])
    include_types = None
    if args.include_types.strip():
        include_types = set([x.strip() for x in args.include_types.split(",") if x.strip()])

    merge_all_flights_to_wide(
        root_dir=root_dir,
        out_dir=out_dir,
        exclude_types=exclude_types,
        include_types=include_types,
        min_rows=args.min_rows,
    )


if __name__ == "__main__":
    main()