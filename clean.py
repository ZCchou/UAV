# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple


def list_csv_files(in_dir: Path) -> List[Path]:
    return sorted([p for p in in_dir.glob("*.csv") if p.is_file()])


def read_columns_only(csv_path: Path) -> List[str]:
    df_head = pd.read_csv(csv_path, nrows=0)
    return list(df_head.columns.astype(str))


def compute_intersection_columns(csv_files: List[Path], must_have=("t",)) -> List[str]:
    if not csv_files:
        raise FileNotFoundError("No CSV files found.")
    inter = set(read_columns_only(csv_files[0]))
    for p in csv_files[1:]:
        inter &= set(read_columns_only(p))
    for c in must_have:
        if c not in inter:
            raise ValueError(f"Required column '{c}' not found in intersection.")
    return ["t"] + sorted([c for c in inter if c != "t"])


def load_wide(csv_path: Path, usecols: List[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    # t 清理：数值化 + 去非有限 + 排序 + 去重
    df["t"] = pd.to_numeric(df["t"], errors="coerce")
    t = df["t"].to_numpy(dtype=np.float64)
    df = df.loc[np.isfinite(t)].copy()
    df = df.sort_values("t", kind="mergesort").drop_duplicates(subset=["t"], keep="last").reset_index(drop=True)
    return df


def drop_all_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in df.columns if c != "t"]
    if not feat_cols:
        return df.iloc[0:0].copy()
    keep = df[feat_cols].notna().any(axis=1)
    return df.loc[keep].copy()


def max_consecutive_true_1d(mask: np.ndarray) -> int:
    """
    计算一维布尔数组中最长连续 True 的长度
    """
    if mask.size == 0:
        return 0
    x = mask.astype(np.int8)
    padded = np.concatenate(([0], x, [0]))
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    if starts.size == 0:
        return 0
    return int(np.max(ends - starts))


def max_consecutive_true_per_col(mask_2d: np.ndarray) -> np.ndarray:
    """
    mask_2d: (n_samples, n_features) 的布尔矩阵
    返回每一列最长连续 True 的长度
    """
    if mask_2d.ndim != 2:
        raise ValueError("mask_2d must be 2D.")
    n_features = mask_2d.shape[1]
    out = np.zeros(n_features, dtype=np.int64)
    for j in range(n_features):
        out[j] = max_consecutive_true_1d(mask_2d[:, j])
    return out


def pairwise_corr_with_nan(X: np.ndarray, min_pair: int = 200) -> np.ndarray:
    """
    X: (n_samples, n_features) float, NaN allowed
    返回: (n_features, n_features) 相关系数矩阵（对角=1，无法计算=0）
    对每一对特征，仅使用两者同时非 NaN 的样本（pairwise complete）
    """
    n, d = X.shape
    C = np.zeros((d, d), dtype=np.float32)
    np.fill_diagonal(C, 1.0)

    for i in range(d):
        xi = X[:, i]
        mi = np.isfinite(xi)
        for j in range(i + 1, d):
            xj = X[:, j]
            mj = np.isfinite(xj)
            m = mi & mj
            cnt = int(m.sum())
            if cnt < min_pair:
                continue
            a = xi[m].astype(np.float64)
            b = xj[m].astype(np.float64)
            a = a - a.mean()
            b = b - b.mean()
            denom = np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())
            if denom <= 0:
                continue
            corr = float((a * b).sum() / denom)
            C[i, j] = corr
            C[j, i] = corr
    return C


def greedy_drop_redundant_by_corr(
    cols: List[str],
    X: np.ndarray,
    nonmissing_cnt: pd.Series,
    corr_th: float = 0.98,
    min_pair: int = 200,
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """
    在全局抽样数据上做“冗余特征剔除”，保留原始列（不改变缺失形态）
    策略：按非空次数从多到少排序，贪心选代表列。
    若某列与已保留列中任意一个 abs(corr) >= corr_th，则认为冗余并丢弃。
    返回：kept_cols, dropped_cols, dropped_to_kept(丢弃->代表列)
    """
    if len(cols) == 0:
        return [], [], {}

    C = pairwise_corr_with_nan(X, min_pair=min_pair)
    idx = {c: k for k, c in enumerate(cols)}
    cols_sorted = sorted(cols, key=lambda c: int(nonmissing_cnt.get(c, 0)), reverse=True)

    kept: List[str] = []
    dropped: List[str] = []
    dropped_to_kept: Dict[str, str] = {}

    for c in cols_sorted:
        ic = idx[c]
        best_rep = None
        best_abs = -1.0

        redundant = False
        for rep in kept:
            ir = idx[rep]
            v = float(C[ic, ir])
            av = abs(v)
            if av > best_abs:
                best_abs = av
                best_rep = rep
            if av >= corr_th:
                redundant = True
                break

        if redundant and best_rep is not None:
            dropped.append(c)
            dropped_to_kept[c] = best_rep
        else:
            kept.append(c)

    return kept, dropped, dropped_to_kept


def main():
    # ================== 你只需要改这里 ==================
    in_dir = Path(r"./processed/wide_flights")
    out_dir = Path(r"./processed/wide_flights_clean")

    # 覆盖率阈值：列在全体数据中非空比例至少达到多少才保留
    min_nonmissing_ratio = 0.001     # 0.1%
    # 绝对非空次数阈值（更硬）：小数据集可以调小
    min_nonmissing_count = 100

    # 新增：长连续缺失段剔除阈值
    # 若某个特征在任意单个 flight 内，连续缺失长度超过该阈值，则剔除
    max_missing_run_count = 500
    # 若某个特征在任意单个 flight 内，最长连续缺失段占该 flight 长度超过该比例，则剔除
    max_missing_run_ratio = 0.30

    # 全0列判定：所有 flight 的所有有效值都等于 0 才算全0列
    eps_zero = 0.0  # 严格0；如担心浮点噪声可改 1e-12 并用 abs>eps

    # winsorize 分位数
    q_low = 0.005
    q_high = 0.995

    # IQR-derived scale 太小就视为“近常数列”剔除
    min_scale = 1e-6

    # 抽样行数（用于估计分位数/median/IQR）
    samples_per_file = 5000

    # soft-clip（tanh）开关
    use_soft_clip = True
    soft_clip_alpha = 3.0  # 3~5 常用

    # ===== 冗余维度剔除（保持缺失形态：不插补、不生成新特征，只删列）=====
    enable_drop_redundant = True
    corr_threshold = 0.98     # 0.95/0.98/0.99 都常用
    corr_min_pair = 200       # 两列同时有值的样本数不足则不判断相关
    # =====================================================

    out_dir.mkdir(parents=True, exist_ok=True)
    files = list_csv_files(in_dir)
    if not files:
        raise FileNotFoundError(in_dir)

    # 1) 先取交集列
    inter_cols = compute_intersection_columns(files, must_have=("t",))
    feat_cols = [c for c in inter_cols if c != "t"]
    print(f"[INFO] files={len(files)} | intersection feats={len(feat_cols)}")

    # 2) 第一遍：统计每列非空次数、以及“非零有效值”是否出现过（用于剔除全0列）
    #    同时统计：每列在单个 flight 中出现过的最长连续缺失段
    total_rows = 0
    nonmissing_cnt = pd.Series(0, index=feat_cols, dtype=np.int64)
    nonzero_cnt = pd.Series(0, index=feat_cols, dtype=np.int64)

    longest_nan_run_cnt = pd.Series(0, index=feat_cols, dtype=np.int64)
    longest_nan_run_ratio = pd.Series(0.0, index=feat_cols, dtype=np.float64)

    sample_pool = []

    for p in files:
        df = load_wide(p, usecols=inter_cols)
        df = drop_all_empty_rows(df)
        total_rows += len(df)

        arr = df[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).copy()
        arr[~np.isfinite(arr)] = np.nan

        finite_mask = np.isfinite(arr)
        nonmissing_cnt += finite_mask.sum(axis=0)
        nonzero_cnt += ((finite_mask) & (arr != eps_zero)).sum(axis=0)

        # 新增：统计当前 flight 中每列最长连续 NaN 段
        if arr.shape[0] > 0:
            nan_mask = ~finite_mask
            cur_max_run = max_consecutive_true_per_col(nan_mask)
            cur_max_run_ratio = cur_max_run / max(1, arr.shape[0])

            longest_nan_run_cnt = np.maximum(longest_nan_run_cnt.to_numpy(), cur_max_run)
            longest_nan_run_ratio = np.maximum(longest_nan_run_ratio.to_numpy(), cur_max_run_ratio)

            longest_nan_run_cnt = pd.Series(longest_nan_run_cnt, index=feat_cols, dtype=np.int64)
            longest_nan_run_ratio = pd.Series(longest_nan_run_ratio, index=feat_cols, dtype=np.float64)

        # 抽样用于估计分位数/median/IQR
        if len(df) > 0:
            take = min(samples_per_file, len(df))
            samp = df.sample(n=take, random_state=0)[feat_cols].apply(pd.to_numeric, errors="coerce")
            samp = samp.replace([np.inf, -np.inf], np.nan)
            sample_pool.append(samp)

    sample_df = pd.concat(sample_pool, axis=0, ignore_index=True) if sample_pool else pd.DataFrame(columns=feat_cols)
    nonmissing_ratio = nonmissing_cnt / max(1, total_rows)

    # 3) 选列：覆盖率足够 + 非空次数足够 + 没有长连续缺失 + 不是全0列
    keep_cols = []
    dropped_allzero = []
    dropped_sparse = []
    dropped_longgap = []

    for c in feat_cols:
        ok_sparse = (nonmissing_ratio[c] >= min_nonmissing_ratio) and (nonmissing_cnt[c] >= min_nonmissing_count)
        if not ok_sparse:
            dropped_sparse.append(c)
            continue

        too_long_gap = (
            (longest_nan_run_cnt[c] >= max_missing_run_count) or
            (longest_nan_run_ratio[c] >= max_missing_run_ratio)
        )
        if too_long_gap:
            dropped_longgap.append(c)
            continue

        if nonzero_cnt[c] == 0:
            dropped_allzero.append(c)
            continue

        keep_cols.append(c)

    print(f"[INFO] total_rows={total_rows}")
    print(
        f"[INFO] kept_feats(after sparse+longgap+allzero)={len(keep_cols)} "
        f"| dropped_sparse={len(dropped_sparse)} "
        f"| dropped_longgap={len(dropped_longgap)} "
        f"| dropped_allzero={len(dropped_allzero)}"
    )

    # 4) 基于抽样估计：winsorize阈值 + median + IQR-derived scale，并剔除 scale 过小的列
    stats = {}
    keep_cols2 = []
    dropped_small_scale = []

    for c in keep_cols:
        x = pd.to_numeric(sample_df[c], errors="coerce").to_numpy(dtype=np.float64)
        x = x[np.isfinite(x)]
        if x.size == 0:
            dropped_small_scale.append(c)
            continue

        lo_ = float(np.quantile(x, q_low))
        hi_ = float(np.quantile(x, q_high))
        med_ = float(np.median(x))
        q1 = float(np.quantile(x, 0.25))
        q3 = float(np.quantile(x, 0.75))
        iqr = q3 - q1

        scale_ = float(iqr / 1.349) if iqr > 0 else 0.0
        if scale_ < min_scale:
            dropped_small_scale.append(c)
            continue

        stats[c] = dict(med=med_, scale=scale_, lo=lo_, hi=hi_)
        keep_cols2.append(c)

    keep_cols = keep_cols2
    print(f"[INFO] kept_feats(final_before_corr)={len(keep_cols)} | dropped_small_scale={len(dropped_small_scale)}")

    # ===== 4.5) 冗余维度剔除（不插补，保持缺失形态）=====
    dropped_redundant = []
    dropped_redundant_map = {}

    if enable_drop_redundant and len(keep_cols) > 1:
        med = np.array([stats[c]["med"] for c in keep_cols], dtype=np.float32)
        scale = np.array([stats[c]["scale"] for c in keep_cols], dtype=np.float32)
        lo = np.array([stats[c]["lo"] for c in keep_cols], dtype=np.float32)
        hi = np.array([stats[c]["hi"] for c in keep_cols], dtype=np.float32)

        S = sample_df[keep_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        S = S.to_numpy(dtype=np.float32, copy=True)

        # winsorize（保持 NaN）
        S = np.where(np.isfinite(S), np.clip(S, lo, hi), np.nan)

        # robust z-score（保持 NaN）
        denom = np.maximum(scale, min_scale).astype(np.float32)
        S = (S - med) / denom

        if use_soft_clip:
            a = float(soft_clip_alpha)
            S = np.where(np.isfinite(S), np.tanh(S / a) * a, np.nan)

        kept2, dropped_redundant, dropped_redundant_map = greedy_drop_redundant_by_corr(
            cols=keep_cols,
            X=S,
            nonmissing_cnt=nonmissing_cnt,
            corr_th=float(corr_threshold),
            min_pair=int(corr_min_pair),
        )
        print(f"[INFO] drop_redundant: kept={len(kept2)} dropped={len(dropped_redundant)} (th={corr_threshold})")
        keep_cols = kept2

    # 保存剔除列（便于追溯）
    pd.Series(dropped_allzero).to_csv(out_dir / "dropped_allzero_columns.csv", index=False, header=False, encoding="utf-8-sig")
    pd.Series(dropped_sparse).to_csv(out_dir / "dropped_sparse_columns.csv", index=False, header=False, encoding="utf-8-sig")
    pd.Series(dropped_longgap).to_csv(out_dir / "dropped_longgap_columns.csv", index=False, header=False, encoding="utf-8-sig")
    pd.Series(dropped_small_scale).to_csv(out_dir / "dropped_small_scale_columns.csv", index=False, header=False, encoding="utf-8-sig")
    pd.Series(dropped_redundant).to_csv(out_dir / "dropped_redundant_by_corr.csv", index=False, header=False, encoding="utf-8-sig")

    # 新增：保存长连续缺失统计信息，便于追溯
    pd.DataFrame({
        "feature": feat_cols,
        "nonmissing_count": [int(nonmissing_cnt[c]) for c in feat_cols],
        "nonmissing_ratio": [float(nonmissing_ratio[c]) for c in feat_cols],
        "longest_nan_run_count": [int(longest_nan_run_cnt[c]) for c in feat_cols],
        "longest_nan_run_ratio": [float(longest_nan_run_ratio[c]) for c in feat_cols],
    }).to_csv(out_dir / "feature_missing_run_stats.csv", index=False, encoding="utf-8-sig")

    if dropped_redundant_map:
        pd.DataFrame(
            {"dropped": list(dropped_redundant_map.keys()), "kept_rep": list(dropped_redundant_map.values())}
        ).to_csv(out_dir / "dropped_redundant_map.csv", index=False, encoding="utf-8-sig")

    # ===== 重新按最终 keep_cols 生成 stats 向量并保存 =====
    selected_cols = ["t"] + keep_cols
    pd.Series(selected_cols).to_csv(out_dir / "selected_columns.csv", index=False, header=False, encoding="utf-8-sig")

    med = np.array([stats[c]["med"] for c in keep_cols], dtype=np.float32)
    scale = np.array([stats[c]["scale"] for c in keep_cols], dtype=np.float32)
    lo = np.array([stats[c]["lo"] for c in keep_cols], dtype=np.float32)
    hi = np.array([stats[c]["hi"] for c in keep_cols], dtype=np.float32)

    np.savez_compressed(
        out_dir / "feature_stats.npz",
        cols=np.array(keep_cols),
        med=med, scale=scale, lo=lo, hi=hi
    )

    # 5) 第二遍：逐文件清洗+落盘（winsorize + robust z-score；可选 soft-clip）
    out_flight_dir = out_dir / "csv"
    out_flight_dir.mkdir(parents=True, exist_ok=True)

    for i, p in enumerate(files, 1):
        df = load_wide(p, usecols=selected_cols)
        df = drop_all_empty_rows(df).reset_index(drop=True)

        X = df[keep_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32).copy()
        X[~np.isfinite(X)] = np.nan

        # winsorize（不插值；保持 NaN）
        X = np.where(np.isfinite(X), np.clip(X, lo, hi), np.nan)

        # robust z-score（保持 NaN）
        denom = np.maximum(scale, min_scale).astype(np.float32)
        Xs = (X - med) / denom

        # soft-clip（保持 NaN）
        if use_soft_clip:
            a = float(soft_clip_alpha)
            Xs = np.where(np.isfinite(Xs), np.tanh(Xs / a) * a, np.nan)

        df_out = pd.DataFrame(Xs, columns=keep_cols)
        df_out.insert(0, "t", df["t"].to_numpy(dtype=np.float32))

        df_out = drop_all_empty_rows(df_out).reset_index(drop=True)

        out_path = out_flight_dir / f"{p.stem}.csv"
        df_out.to_csv(out_path, index=False, encoding="utf-8-sig")

        if i % 10 == 0 or i == len(files):
            print(f"[INFO] cleaned {i}/{len(files)}")

    print("[OK] cleaned dataset saved to:", out_dir)
    print("[OK] selected columns saved to:", out_dir / "selected_columns.csv")
    print("[OK] feature stats saved to:", out_dir / "feature_stats.npz")
    print("[OK] missing-run stats saved to:", out_dir / "feature_missing_run_stats.csv")
    print("[OK] dropped longgap saved to:", out_dir / "dropped_longgap_columns.csv")
    if enable_drop_redundant:
        print("[OK] dropped redundant saved to:", out_dir / "dropped_redundant_by_corr.csv")


if __name__ == "__main__":
    main()# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple


def list_csv_files(in_dir: Path) -> List[Path]:
    return sorted([p for p in in_dir.glob("*.csv") if p.is_file()])


def read_columns_only(csv_path: Path) -> List[str]:
    df_head = pd.read_csv(csv_path, nrows=0)
    return list(df_head.columns.astype(str))


def compute_intersection_columns(csv_files: List[Path], must_have=("t",)) -> List[str]:
    if not csv_files:
        raise FileNotFoundError("No CSV files found.")
    inter = set(read_columns_only(csv_files[0]))
    for p in csv_files[1:]:
        inter &= set(read_columns_only(p))
    for c in must_have:
        if c not in inter:
            raise ValueError(f"Required column '{c}' not found in intersection.")
    return ["t"] + sorted([c for c in inter if c != "t"])


def load_wide(csv_path: Path, usecols: List[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    # t 清理：数值化 + 去非有限 + 排序 + 去重
    df["t"] = pd.to_numeric(df["t"], errors="coerce")
    t = df["t"].to_numpy(dtype=np.float64)
    df = df.loc[np.isfinite(t)].copy()
    df = df.sort_values("t", kind="mergesort").drop_duplicates(subset=["t"], keep="last").reset_index(drop=True)
    return df


def drop_all_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in df.columns if c != "t"]
    if not feat_cols:
        return df.iloc[0:0].copy()
    keep = df[feat_cols].notna().any(axis=1)
    return df.loc[keep].copy()


def max_consecutive_true_1d(mask: np.ndarray) -> int:
    """
    计算一维布尔数组中最长连续 True 的长度
    """
    if mask.size == 0:
        return 0
    x = mask.astype(np.int8)
    padded = np.concatenate(([0], x, [0]))
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    if starts.size == 0:
        return 0
    return int(np.max(ends - starts))


def max_consecutive_true_per_col(mask_2d: np.ndarray) -> np.ndarray:
    """
    mask_2d: (n_samples, n_features) 的布尔矩阵
    返回每一列最长连续 True 的长度
    """
    if mask_2d.ndim != 2:
        raise ValueError("mask_2d must be 2D.")
    n_features = mask_2d.shape[1]
    out = np.zeros(n_features, dtype=np.int64)
    for j in range(n_features):
        out[j] = max_consecutive_true_1d(mask_2d[:, j])
    return out


def pairwise_corr_with_nan(X: np.ndarray, min_pair: int = 200) -> np.ndarray:
    """
    X: (n_samples, n_features) float, NaN allowed
    返回: (n_features, n_features) 相关系数矩阵（对角=1，无法计算=0）
    对每一对特征，仅使用两者同时非 NaN 的样本（pairwise complete）
    """
    n, d = X.shape
    C = np.zeros((d, d), dtype=np.float32)
    np.fill_diagonal(C, 1.0)

    for i in range(d):
        xi = X[:, i]
        mi = np.isfinite(xi)
        for j in range(i + 1, d):
            xj = X[:, j]
            mj = np.isfinite(xj)
            m = mi & mj
            cnt = int(m.sum())
            if cnt < min_pair:
                continue
            a = xi[m].astype(np.float64)
            b = xj[m].astype(np.float64)
            a = a - a.mean()
            b = b - b.mean()
            denom = np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())
            if denom <= 0:
                continue
            corr = float((a * b).sum() / denom)
            C[i, j] = corr
            C[j, i] = corr
    return C


def greedy_drop_redundant_by_corr(
    cols: List[str],
    X: np.ndarray,
    nonmissing_cnt: pd.Series,
    corr_th: float = 0.98,
    min_pair: int = 200,
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """
    在全局抽样数据上做“冗余特征剔除”，保留原始列（不改变缺失形态）
    策略：按非空次数从多到少排序，贪心选代表列。
    若某列与已保留列中任意一个 abs(corr) >= corr_th，则认为冗余并丢弃。
    返回：kept_cols, dropped_cols, dropped_to_kept(丢弃->代表列)
    """
    if len(cols) == 0:
        return [], [], {}

    C = pairwise_corr_with_nan(X, min_pair=min_pair)
    idx = {c: k for k, c in enumerate(cols)}
    cols_sorted = sorted(cols, key=lambda c: int(nonmissing_cnt.get(c, 0)), reverse=True)

    kept: List[str] = []
    dropped: List[str] = []
    dropped_to_kept: Dict[str, str] = {}

    for c in cols_sorted:
        ic = idx[c]
        best_rep = None
        best_abs = -1.0

        redundant = False
        for rep in kept:
            ir = idx[rep]
            v = float(C[ic, ir])
            av = abs(v)
            if av > best_abs:
                best_abs = av
                best_rep = rep
            if av >= corr_th:
                redundant = True
                break

        if redundant and best_rep is not None:
            dropped.append(c)
            dropped_to_kept[c] = best_rep
        else:
            kept.append(c)

    return kept, dropped, dropped_to_kept


def main():
    # ================== 你只需要改这里 ==================
    in_dir = Path(r".\processed\nofaliuredata")
    out_dir = Path(r".\processed\nofailure_clean")

    # 覆盖率阈值：列在全体数据中非空比例至少达到多少才保留
    min_nonmissing_ratio = 0.001     # 0.1%
    # 绝对非空次数阈值（更硬）：小数据集可以调小
    min_nonmissing_count = 100

    # 新增：长连续缺失段剔除阈值
    # 若某个特征在任意单个 flight 内，连续缺失长度超过该阈值，则剔除
    max_missing_run_count = 500
    # 若某个特征在任意单个 flight 内，最长连续缺失段占该 flight 长度超过该比例，则剔除
    max_missing_run_ratio = 0.30

    # 全0列判定：所有 flight 的所有有效值都等于 0 才算全0列
    eps_zero = 0.0  # 严格0；如担心浮点噪声可改 1e-12 并用 abs>eps

    # winsorize 分位数
    q_low = 0.005
    q_high = 0.995

    # IQR-derived scale 太小就视为“近常数列”剔除
    min_scale = 1e-6

    # 抽样行数（用于估计分位数/median/IQR）
    samples_per_file = 5000

    # soft-clip（tanh）开关
    use_soft_clip = True
    soft_clip_alpha = 3.0  # 3~5 常用

    # ===== 冗余维度剔除（保持缺失形态：不插补、不生成新特征，只删列）=====
    enable_drop_redundant = True
    corr_threshold = 0.98     # 0.95/0.98/0.99 都常用
    corr_min_pair = 200       # 两列同时有值的样本数不足则不判断相关
    # =====================================================

    out_dir.mkdir(parents=True, exist_ok=True)
    files = list_csv_files(in_dir)
    if not files:
        raise FileNotFoundError(in_dir)

    # 1) 先取交集列
    inter_cols = compute_intersection_columns(files, must_have=("t",))
    feat_cols = [c for c in inter_cols if c != "t"]
    print(f"[INFO] files={len(files)} | intersection feats={len(feat_cols)}")

    # 2) 第一遍：统计每列非空次数、以及“非零有效值”是否出现过（用于剔除全0列）
    #    同时统计：每列在单个 flight 中出现过的最长连续缺失段
    total_rows = 0
    nonmissing_cnt = pd.Series(0, index=feat_cols, dtype=np.int64)
    nonzero_cnt = pd.Series(0, index=feat_cols, dtype=np.int64)

    longest_nan_run_cnt = pd.Series(0, index=feat_cols, dtype=np.int64)
    longest_nan_run_ratio = pd.Series(0.0, index=feat_cols, dtype=np.float64)

    sample_pool = []

    for p in files:
        df = load_wide(p, usecols=inter_cols)
        df = drop_all_empty_rows(df)
        total_rows += len(df)

        arr = df[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).copy()
        arr[~np.isfinite(arr)] = np.nan

        finite_mask = np.isfinite(arr)
        nonmissing_cnt += finite_mask.sum(axis=0)
        nonzero_cnt += ((finite_mask) & (arr != eps_zero)).sum(axis=0)

        # 新增：统计当前 flight 中每列最长连续 NaN 段
        if arr.shape[0] > 0:
            nan_mask = ~finite_mask
            cur_max_run = max_consecutive_true_per_col(nan_mask)
            cur_max_run_ratio = cur_max_run / max(1, arr.shape[0])

            longest_nan_run_cnt = np.maximum(longest_nan_run_cnt.to_numpy(), cur_max_run)
            longest_nan_run_ratio = np.maximum(longest_nan_run_ratio.to_numpy(), cur_max_run_ratio)

            longest_nan_run_cnt = pd.Series(longest_nan_run_cnt, index=feat_cols, dtype=np.int64)
            longest_nan_run_ratio = pd.Series(longest_nan_run_ratio, index=feat_cols, dtype=np.float64)

        # 抽样用于估计分位数/median/IQR
        if len(df) > 0:
            take = min(samples_per_file, len(df))
            samp = df.sample(n=take, random_state=0)[feat_cols].apply(pd.to_numeric, errors="coerce")
            samp = samp.replace([np.inf, -np.inf], np.nan)
            sample_pool.append(samp)

    sample_df = pd.concat(sample_pool, axis=0, ignore_index=True) if sample_pool else pd.DataFrame(columns=feat_cols)
    nonmissing_ratio = nonmissing_cnt / max(1, total_rows)

    # 3) 选列：覆盖率足够 + 非空次数足够 + 没有长连续缺失 + 不是全0列
    keep_cols = []
    dropped_allzero = []
    dropped_sparse = []
    dropped_longgap = []

    for c in feat_cols:
        ok_sparse = (nonmissing_ratio[c] >= min_nonmissing_ratio) and (nonmissing_cnt[c] >= min_nonmissing_count)
        if not ok_sparse:
            dropped_sparse.append(c)
            continue

        too_long_gap = (
            (longest_nan_run_cnt[c] >= max_missing_run_count) or
            (longest_nan_run_ratio[c] >= max_missing_run_ratio)
        )
        if too_long_gap:
            dropped_longgap.append(c)
            continue

        if nonzero_cnt[c] == 0:
            dropped_allzero.append(c)
            continue

        keep_cols.append(c)

    print(f"[INFO] total_rows={total_rows}")
    print(
        f"[INFO] kept_feats(after sparse+longgap+allzero)={len(keep_cols)} "
        f"| dropped_sparse={len(dropped_sparse)} "
        f"| dropped_longgap={len(dropped_longgap)} "
        f"| dropped_allzero={len(dropped_allzero)}"
    )

    # 4) 基于抽样估计：winsorize阈值 + median + IQR-derived scale，并剔除 scale 过小的列
    stats = {}
    keep_cols2 = []
    dropped_small_scale = []

    for c in keep_cols:
        x = pd.to_numeric(sample_df[c], errors="coerce").to_numpy(dtype=np.float64)
        x = x[np.isfinite(x)]
        if x.size == 0:
            dropped_small_scale.append(c)
            continue

        lo_ = float(np.quantile(x, q_low))
        hi_ = float(np.quantile(x, q_high))
        med_ = float(np.median(x))
        q1 = float(np.quantile(x, 0.25))
        q3 = float(np.quantile(x, 0.75))
        iqr = q3 - q1

        scale_ = float(iqr / 1.349) if iqr > 0 else 0.0
        if scale_ < min_scale:
            dropped_small_scale.append(c)
            continue

        stats[c] = dict(med=med_, scale=scale_, lo=lo_, hi=hi_)
        keep_cols2.append(c)

    keep_cols = keep_cols2
    print(f"[INFO] kept_feats(final_before_corr)={len(keep_cols)} | dropped_small_scale={len(dropped_small_scale)}")

    # ===== 4.5) 冗余维度剔除（不插补，保持缺失形态）=====
    dropped_redundant = []
    dropped_redundant_map = {}

    if enable_drop_redundant and len(keep_cols) > 1:
        med = np.array([stats[c]["med"] for c in keep_cols], dtype=np.float32)
        scale = np.array([stats[c]["scale"] for c in keep_cols], dtype=np.float32)
        lo = np.array([stats[c]["lo"] for c in keep_cols], dtype=np.float32)
        hi = np.array([stats[c]["hi"] for c in keep_cols], dtype=np.float32)

        S = sample_df[keep_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        S = S.to_numpy(dtype=np.float32, copy=True)

        # winsorize（保持 NaN）
        S = np.where(np.isfinite(S), np.clip(S, lo, hi), np.nan)

        # robust z-score（保持 NaN）
        denom = np.maximum(scale, min_scale).astype(np.float32)
        S = (S - med) / denom

        if use_soft_clip:
            a = float(soft_clip_alpha)
            S = np.where(np.isfinite(S), np.tanh(S / a) * a, np.nan)

        kept2, dropped_redundant, dropped_redundant_map = greedy_drop_redundant_by_corr(
            cols=keep_cols,
            X=S,
            nonmissing_cnt=nonmissing_cnt,
            corr_th=float(corr_threshold),
            min_pair=int(corr_min_pair),
        )
        print(f"[INFO] drop_redundant: kept={len(kept2)} dropped={len(dropped_redundant)} (th={corr_threshold})")
        keep_cols = kept2

    # 保存剔除列（便于追溯）
    pd.Series(dropped_allzero).to_csv(out_dir / "dropped_allzero_columns.csv", index=False, header=False, encoding="utf-8-sig")
    pd.Series(dropped_sparse).to_csv(out_dir / "dropped_sparse_columns.csv", index=False, header=False, encoding="utf-8-sig")
    pd.Series(dropped_longgap).to_csv(out_dir / "dropped_longgap_columns.csv", index=False, header=False, encoding="utf-8-sig")
    pd.Series(dropped_small_scale).to_csv(out_dir / "dropped_small_scale_columns.csv", index=False, header=False, encoding="utf-8-sig")
    pd.Series(dropped_redundant).to_csv(out_dir / "dropped_redundant_by_corr.csv", index=False, header=False, encoding="utf-8-sig")

    # 新增：保存长连续缺失统计信息，便于追溯
    pd.DataFrame({
        "feature": feat_cols,
        "nonmissing_count": [int(nonmissing_cnt[c]) for c in feat_cols],
        "nonmissing_ratio": [float(nonmissing_ratio[c]) for c in feat_cols],
        "longest_nan_run_count": [int(longest_nan_run_cnt[c]) for c in feat_cols],
        "longest_nan_run_ratio": [float(longest_nan_run_ratio[c]) for c in feat_cols],
    }).to_csv(out_dir / "feature_missing_run_stats.csv", index=False, encoding="utf-8-sig")

    if dropped_redundant_map:
        pd.DataFrame(
            {"dropped": list(dropped_redundant_map.keys()), "kept_rep": list(dropped_redundant_map.values())}
        ).to_csv(out_dir / "dropped_redundant_map.csv", index=False, encoding="utf-8-sig")

    # ===== 重新按最终 keep_cols 生成 stats 向量并保存 =====
    selected_cols = ["t"] + keep_cols
    pd.Series(selected_cols).to_csv(out_dir / "selected_columns.csv", index=False, header=False, encoding="utf-8-sig")

    med = np.array([stats[c]["med"] for c in keep_cols], dtype=np.float32)
    scale = np.array([stats[c]["scale"] for c in keep_cols], dtype=np.float32)
    lo = np.array([stats[c]["lo"] for c in keep_cols], dtype=np.float32)
    hi = np.array([stats[c]["hi"] for c in keep_cols], dtype=np.float32)

    np.savez_compressed(
        out_dir / "feature_stats.npz",
        cols=np.array(keep_cols),
        med=med, scale=scale, lo=lo, hi=hi
    )

    # 5) 第二遍：逐文件清洗+落盘（winsorize + robust z-score；可选 soft-clip）
    out_flight_dir = out_dir / "csv"
    out_flight_dir.mkdir(parents=True, exist_ok=True)

    for i, p in enumerate(files, 1):
        df = load_wide(p, usecols=selected_cols)
        df = drop_all_empty_rows(df).reset_index(drop=True)

        X = df[keep_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32).copy()
        X[~np.isfinite(X)] = np.nan

        # winsorize（不插值；保持 NaN）
        X = np.where(np.isfinite(X), np.clip(X, lo, hi), np.nan)

        # robust z-score（保持 NaN）
        denom = np.maximum(scale, min_scale).astype(np.float32)
        Xs = (X - med) / denom

        # soft-clip（保持 NaN）
        if use_soft_clip:
            a = float(soft_clip_alpha)
            Xs = np.where(np.isfinite(Xs), np.tanh(Xs / a) * a, np.nan)

        df_out = pd.DataFrame(Xs, columns=keep_cols)
        df_out.insert(0, "t", df["t"].to_numpy(dtype=np.float32))

        df_out = drop_all_empty_rows(df_out).reset_index(drop=True)

        out_path = out_flight_dir / f"{p.stem}.csv"
        df_out.to_csv(out_path, index=False, encoding="utf-8-sig")

        if i % 10 == 0 or i == len(files):
            print(f"[INFO] cleaned {i}/{len(files)}")

    print("[OK] cleaned dataset saved to:", out_dir)
    print("[OK] selected columns saved to:", out_dir / "selected_columns.csv")
    print("[OK] feature stats saved to:", out_dir / "feature_stats.npz")
    print("[OK] missing-run stats saved to:", out_dir / "feature_missing_run_stats.csv")
    print("[OK] dropped longgap saved to:", out_dir / "dropped_longgap_columns.csv")
    if enable_drop_redundant:
        print("[OK] dropped redundant saved to:", out_dir / "dropped_redundant_by_corr.csv")


if __name__ == "__main__":
    main()