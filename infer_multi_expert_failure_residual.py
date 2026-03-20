# -*- coding: utf-8 -*-
from pathlib import Path
from typing import Tuple, Dict, Optional
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import matplotlib.pyplot as plt

from config import Config
from models.model import PhaseDiscoveryModel
from models.expert_reconstructor import ExpertReconstructor


# =========================================================
# 路径配置：先确认读入目录
# =========================================================
PATCH_INDEX_FAILURE = Path(r"processed/wide_flights_patches/patch_index_failure.csv")
CLUSTER_DIR = Path(r"runs/phase_discovery/clusters_fit_normal_predict_all")
PRETRAIN_CKPT = Path(r"runs/phase_discovery/best.pt")
EXPERT_DIR = Path(r"runs/phase_discovery/multi_expert_reconstruct")
OUT_DIR = Path(r"runs/phase_discovery/multi_expert_failure_residual")
LABEL_DIR = Path(r"processed/wide_flights_failure_labels")


# =========================================================
# 工具函数
# =========================================================
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


def save_json(obj, path: Path):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def deterministic_subsample(dt, sensor, value, max_events_per_patch: int):
    E = dt.shape[0]
    if E <= max_events_per_patch:
        return dt, sensor, value
    idx = np.linspace(0, E - 1, num=max_events_per_patch, dtype=np.int64)
    return dt[idx], sensor[idx], value[idx]


def infer_num_sensors_from_index(patch_index_csv: Path) -> int:
    df = pd.read_csv(patch_index_csv)
    if len(df) == 0:
        raise ValueError(f"{patch_index_csv} is empty.")
    p = str(df.iloc[0]["npz_path"])
    data = np.load(p)
    return int(data["X"].shape[1])


def parse_cluster_stem(cluster_stem: str) -> Tuple[str, str]:
    if "__" not in cluster_stem:
        return "unknown", cluster_stem
    split_name, flight_name = cluster_stem.split("__", 1)
    return split_name, flight_name


def label_to_color(label: int):
    if int(label) == -1:
        return (0.75, 0.75, 0.75, 1.0)
    cmap = plt.get_cmap("tab20")
    return cmap(int(label) % 20)


def load_failure_label_csv(label_dir: Path, flight: str):
    csv_path = label_dir / f"{flight}.csv"
    if not csv_path.exists():
        return None, csv_path

    df = pd.read_csv(csv_path)
    df = clean_columns(df)

    required_cols = {"t", "anomaly_label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path.name} missing columns: {missing}")

    out = pd.DataFrame({
        "t": pd.to_numeric(df["t"], errors="coerce"),
        "anomaly_label": pd.to_numeric(df["anomaly_label"], errors="coerce"),
    })
    out = out.dropna(subset=["t", "anomaly_label"]).copy()
    out["anomaly_label"] = out["anomaly_label"].astype(int)
    out = out.sort_values("t", kind="mergesort").reset_index(drop=True)
    return out, csv_path


def build_anomaly_intervals(label_df: pd.DataFrame):
    if label_df is None or len(label_df) == 0:
        return []

    t = pd.to_numeric(label_df["t"], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(label_df["anomaly_label"], errors="coerce").fillna(0).to_numpy(dtype=float)
    y = (y != 0).astype(np.int32)

    valid = np.isfinite(t)
    t = t[valid]
    y = y[valid]

    if len(t) == 0:
        return []

    if len(t) >= 2:
        diffs = np.diff(t)
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
        default_step = float(np.median(diffs)) if len(diffs) > 0 else 1e-3
    else:
        default_step = 1e-3

    intervals = []
    start_idx = None

    for i in range(len(y)):
        if y[i] == 1 and start_idx is None:
            start_idx = i
        elif y[i] == 0 and start_idx is not None:
            end_idx = i - 1
            start_t = float(t[start_idx])
            if end_idx + 1 < len(t):
                end_t = float(t[end_idx + 1])
            else:
                end_t = float(t[end_idx] + default_step)
            intervals.append((start_t, end_t))
            start_idx = None

    if start_idx is not None:
        end_idx = len(y) - 1
        start_t = float(t[start_idx])
        end_t = float(t[end_idx] + default_step)
        intervals.append((start_t, end_t))

    return intervals


def add_anomaly_background(ax, label_df: pd.DataFrame, color="#f6b3b3", alpha=0.22):
    intervals = build_anomaly_intervals(label_df)
    for i, (a, b) in enumerate(intervals):
        if np.isfinite(a) and np.isfinite(b) and b > a:
            ax.axvspan(
                a,
                b,
                color=color,
                alpha=alpha,
                linewidth=0,
                label="anomaly region" if i == 0 else None,
                zorder=0,
            )


def robust_abs_zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.zeros_like(values, dtype=float)
    finite = np.isfinite(values)
    if finite.sum() == 0:
        return out
    x = values[finite]
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = max(1.4826 * mad, 1e-6)
    out[finite] = np.abs(x - med) / scale
    return out


def ema_smooth(values: np.ndarray, alpha: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values.copy()
    alpha = float(np.clip(alpha, 1e-4, 1.0))
    out = np.zeros_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def compute_window_missing_features(
    t: np.ndarray,
    X: np.ndarray,
    M: np.ndarray,
    dt_used: np.ndarray,
    sensor_used: np.ndarray,
    num_sensors: int,
    max_events_per_patch: int,
) -> np.ndarray:
    eps = 1e-6

    raw_event_count = int(np.sum(M == 1))
    used_event_count = int(len(dt_used))

    sensor_presence = (np.sum(M, axis=0) > 0).astype(np.float32)
    active_sensor_count = int(sensor_presence.sum())
    sensor_coverage_ratio = float(active_sensor_count) / max(1, int(num_sensors))

    if len(t) >= 2:
        window_duration = float(np.max(t) - np.min(t))
    else:
        window_duration = 0.0

    if len(dt_used) >= 2:
        diffs = np.diff(dt_used.astype(np.float32))
        diffs = diffs[np.isfinite(diffs) & (diffs >= 0)]
        mean_gap = float(np.mean(diffs)) if len(diffs) > 0 else 0.0
        max_gap = float(np.max(diffs)) if len(diffs) > 0 else 0.0
    else:
        mean_gap = 0.0
        max_gap = 0.0

    density = float(used_event_count) / max(window_duration, eps)
    truncation_ratio = float(used_event_count) / max(1, int(max_events_per_patch))
    raw_to_used_ratio = float(used_event_count) / max(1, raw_event_count)

    scalar_feats = np.asarray([
        float(raw_event_count) / max(1, int(max_events_per_patch)),
        truncation_ratio,
        sensor_coverage_ratio,
        window_duration,
        mean_gap,
        max_gap,
        density,
        raw_to_used_ratio,
    ], dtype=np.float32)

    meta = np.concatenate([scalar_feats, sensor_presence.astype(np.float32)], axis=0)
    return meta.astype(np.float32)


# =========================================================
# 加载 backbone
# =========================================================
def load_backbone(cfg: Config, ckpt_path: Path, num_sensors: int, device):
    model = PhaseDiscoveryModel(
        num_sensors=num_sensors,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        ff_dim=cfg.ff_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        time_hidden=cfg.time_mlp_hidden,
        value_hidden=cfg.value_mlp_hidden,
        use_value_normalization=getattr(cfg, "use_sensor_value_normalization", True),
        norm_eps=getattr(cfg, "sensor_norm_eps", 1e-6),
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=False)

    use_norm = getattr(cfg, "use_sensor_value_normalization", True)
    if use_norm:
        sensor_mean = ckpt.get("sensor_mean", None)
        sensor_std = ckpt.get("sensor_std", None)
        if sensor_mean is not None and sensor_std is not None:
            model.set_normalization_stats(
                torch.as_tensor(sensor_mean, dtype=torch.float32),
                torch.as_tensor(sensor_std, dtype=torch.float32),
            )

    model.eval()
    return model


# =========================================================
# 加载所有 expert
# =========================================================
def load_experts(expert_root: Path, device):
    experts: Dict[int, dict] = {}

    expert_dirs = sorted(expert_root.glob("expert_cluster_*"))
    if len(expert_dirs) == 0:
        raise FileNotFoundError(f"No expert_cluster_* found in: {expert_root}")

    for d in expert_dirs:
        ckpt_path = d / "best.pt"
        summary_path = d / "val_residual_summary.json"
        if not ckpt_path.exists():
            continue

        ckpt = torch.load(ckpt_path, map_location=device)
        cluster_id = int(ckpt["cluster_id"])
        d_model = int(ckpt["d_model"])
        meta_dim = int(ckpt.get("meta_dim", 0))
        hidden_dim = int(ckpt.get("hidden_dim", 256))
        dropout = float(ckpt.get("dropout", 0.1))

        model = ExpertReconstructor(
            d_model=d_model,
            meta_dim=meta_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()

        residual_summary = {}
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                residual_summary = json.load(f)

        experts[cluster_id] = {
            "model": model,
            "meta_dim": meta_dim,
            "meta_mean": np.asarray(ckpt.get("meta_mean", np.zeros(meta_dim, dtype=np.float32)), dtype=np.float32),
            "meta_std": np.asarray(ckpt.get("meta_std", np.ones(meta_dim, dtype=np.float32)), dtype=np.float32),
            "residual_summary": residual_summary,
        }

    if len(experts) == 0:
        raise RuntimeError("No valid expert checkpoints loaded.")

    return experts


# =========================================================
# 读取 failure cluster 结果
# =========================================================
def read_failure_cluster_dir(cluster_dir: Path) -> pd.DataFrame:
    rows = []

    cluster_files = sorted(cluster_dir.glob("*.csv"))
    if len(cluster_files) == 0:
        raise FileNotFoundError(f"No cluster csv found in: {cluster_dir}")

    for p in cluster_files:
        split_name, flight_name = parse_cluster_stem(p.stem)
        if split_name != "failure":
            continue

        df = pd.read_csv(p)
        df = clean_columns(df)

        required_cols = {"t_start", "t_end", "cluster_smooth"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{p.name} missing columns: {missing}")

        out = pd.DataFrame({
            "split": split_name,
            "flight": flight_name,
            "t_start": pd.to_numeric(df["t_start"], errors="coerce"),
            "t_end": pd.to_numeric(df["t_end"], errors="coerce"),
            "cluster_smooth": pd.to_numeric(df["cluster_smooth"], errors="coerce").astype("Int64"),
        })
        rows.append(out)

    if len(rows) == 0:
        raise RuntimeError("No failure cluster csv found for inference.")

    all_df = pd.concat(rows, ignore_index=True)
    all_df = all_df.dropna(subset=["t_start", "t_end", "cluster_smooth"]).copy()
    all_df["cluster_smooth"] = all_df["cluster_smooth"].astype(int)
    return all_df


# =========================================================
# 单窗口张量构造
# =========================================================
def build_single_window_tensors(npz_path: str, max_events_per_patch: int, num_sensors: int):
    data = np.load(str(npz_path))
    t = data["t"].astype(np.float32)
    X = data["X"].astype(np.float32)
    M = data["mask"].astype(np.uint8)

    idx_l, idx_d = np.where(M == 1)
    if idx_l.size == 0:
        return None

    dt = t[idx_l] - float(t[0])
    sensor = idx_d.astype(np.int64)
    value = X[idx_l, idx_d].astype(np.float32)

    order = np.argsort(dt, kind="mergesort")
    dt = dt[order]
    sensor = sensor[order]
    value = value[order]

    raw_event_count = int(len(dt))
    dt, sensor, value = deterministic_subsample(
        dt, sensor, value, max_events_per_patch=max_events_per_patch
    )

    meta = compute_window_missing_features(
        t=t,
        X=X,
        M=M,
        dt_used=dt,
        sensor_used=sensor,
        num_sensors=num_sensors,
        max_events_per_patch=max_events_per_patch,
    )

    e = len(dt)
    dt_t = np.zeros((1, 1, e), dtype=np.float32)
    sensor_t = np.zeros((1, 1, e), dtype=np.int64)
    value_t = np.zeros((1, 1, e), dtype=np.float32)
    event_mask_t = np.zeros((1, 1, e), dtype=np.bool_)
    win_mask_t = np.ones((1, 1), dtype=np.bool_)

    dt_t[0, 0, :e] = dt
    sensor_t[0, 0, :e] = sensor
    value_t[0, 0, :e] = value
    event_mask_t[0, 0, :e] = True

    extra = {
        "num_events_raw": raw_event_count,
        "num_events_used": int(e),
        "num_active_sensors": int(np.sum(meta[8:] > 0.5)) if len(meta) >= 8 else np.nan,
        "sensor_coverage_ratio": float(meta[2]) if len(meta) >= 3 else np.nan,
        "window_duration": float(meta[3]) if len(meta) >= 4 else np.nan,
        "mean_event_gap": float(meta[4]) if len(meta) >= 5 else np.nan,
        "max_event_gap": float(meta[5]) if len(meta) >= 6 else np.nan,
    }

    return dt_t, sensor_t, value_t, event_mask_t, win_mask_t, meta, extra


# =========================================================
# 画图：残差沿时间轴（带淡红色异常背景）
# =========================================================
def save_residual_timeline_plot(
    t_mid,
    score_a,
    score_b,
    label_df: pd.DataFrame,
    out_path: Path,
    title: str,
    label_a: str,
    label_b: str,
    ylabel: str,
):
    t_mid = np.asarray(t_mid, dtype=float)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)

    fig = plt.figure(figsize=(15, 5))
    ax = plt.gca()

    add_anomaly_background(ax, label_df)

    ax.plot(t_mid, score_a, linewidth=1.2, label=label_a, zorder=2)
    ax.plot(t_mid, score_b, linewidth=1.0, label=label_b, zorder=2)

    ax.set_xlabel("relative time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linewidth=0.3, alpha=0.7)
    ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def save_score_with_cluster_plot(
    t_start,
    t_end,
    t_mid,
    score,
    labels,
    label_df: pd.DataFrame,
    out_path: Path,
    title: str,
    score_label: str,
):
    t_start = np.asarray(t_start, dtype=float)
    t_end = np.asarray(t_end, dtype=float)
    t_mid = np.asarray(t_mid, dtype=float)
    score = np.asarray(score, dtype=float)
    labels = np.asarray(labels, dtype=int)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(16, 6),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    ax0, ax1 = axes

    add_anomaly_background(ax0, label_df)
    ax0.plot(t_mid, score, linewidth=1.2, label=score_label, zorder=2)
    ax0.set_ylabel(score_label)
    ax0.set_title(title)
    ax0.grid(True, linewidth=0.3, alpha=0.7)
    ax0.legend()

    for a, b, lab in zip(t_start, t_end, labels):
        ax1.add_patch(
            plt.Rectangle(
                (a, 0),
                max(1e-6, b - a),
                1,
                color=label_to_color(int(lab)),
                linewidth=0,
            )
        )
        ax1.text((a + b) / 2, 0.5, str(int(lab)), ha="center", va="center", fontsize=8)

    ax1.set_ylim(0, 1)
    ax1.set_yticks([])
    ax1.set_ylabel("cluster")
    ax1.set_xlabel("relative time (s)")
    ax1.grid(True, axis="x", linewidth=0.3, alpha=0.7)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def normalize_by_cluster_reference(value: float, ref: Optional[float]) -> float:
    if ref is None or (not np.isfinite(ref)) or ref <= 1e-12:
        return float(value)
    return float(value) / float(ref)


# =========================================================
# 主流程
# =========================================================
@torch.no_grad()
def main():
    cfg = Config()
    ensure_dir(OUT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[INFO] failure patch index :", PATCH_INDEX_FAILURE)
    print("[INFO] cluster dir         :", CLUSTER_DIR)
    print("[INFO] pretrained ckpt     :", PRETRAIN_CKPT)
    print("[INFO] expert dir          :", EXPERT_DIR)
    print("[INFO] label dir           :", LABEL_DIR)
    print("[INFO] output dir          :", OUT_DIR)

    if not PATCH_INDEX_FAILURE.exists():
        raise FileNotFoundError(f"Not found: {PATCH_INDEX_FAILURE}")
    if not CLUSTER_DIR.exists():
        raise FileNotFoundError(f"Not found: {CLUSTER_DIR}")
    if not PRETRAIN_CKPT.exists():
        raise FileNotFoundError(f"Not found: {PRETRAIN_CKPT}")
    if not EXPERT_DIR.exists():
        raise FileNotFoundError(f"Not found: {EXPERT_DIR}")

    failure_patch_df = pd.read_csv(PATCH_INDEX_FAILURE)
    failure_patch_df = clean_columns(failure_patch_df)
    failure_patch_df["t_start"] = pd.to_numeric(failure_patch_df["t_start"], errors="coerce")
    failure_patch_df["t_end"] = pd.to_numeric(failure_patch_df["t_end"], errors="coerce")

    failure_cluster_df = read_failure_cluster_dir(CLUSTER_DIR)

    merge_cols = ["flight", "t_start", "t_end"]
    merged = failure_patch_df.merge(
        failure_cluster_df[["flight", "t_start", "t_end", "cluster_smooth"]],
        on=merge_cols,
        how="inner",
    )

    if len(merged) == 0:
        raise RuntimeError(
            "patch_index_failure.csv 与 failure 聚类结果没有匹配到任何窗口。"
        )

    num_sensors = infer_num_sensors_from_index(PATCH_INDEX_FAILURE)
    backbone = load_backbone(cfg, PRETRAIN_CKPT, num_sensors=num_sensors, device=device)
    experts = load_experts(EXPERT_DIR, device=device)

    print("[INFO] loaded expert ids:", sorted(experts.keys()))
    print("[INFO] matched failure windows:", len(merged))

    all_rows = []

    for _, r in tqdm(merged.iterrows(), total=len(merged), desc="infer failure residual"):
        built = build_single_window_tensors(
            npz_path=str(r["npz_path"]),
            max_events_per_patch=cfg.max_events_per_patch,
            num_sensors=num_sensors,
        )
        if built is None:
            continue

        cluster_id = int(r["cluster_smooth"])
        if cluster_id not in experts:
            all_rows.append({
                "flight": str(r["flight"]),
                "t_start": float(r["t_start"]),
                "t_end": float(r["t_end"]),
                "cluster": cluster_id,
                "h_mse_residual": np.nan,
                "meta_mse_residual": np.nan,
                "status": "missing_expert",
            })
            continue

        dt_t, sensor_t, value_t, event_mask_t, win_mask_t, meta_raw, extra = built
        dt_t = torch.from_numpy(dt_t).float().to(device)
        sensor_t = torch.from_numpy(sensor_t).long().to(device)
        value_t = torch.from_numpy(value_t).float().to(device)
        event_mask_t = torch.from_numpy(event_mask_t).bool().to(device)
        win_mask_t = torch.from_numpy(win_mask_t).bool().to(device)

        h, z = backbone.encode_windows(dt_t, sensor_t, value_t, event_mask_t, win_mask_t)
        h_true = h.squeeze(0).squeeze(0)
        z_feat = z.squeeze(0).squeeze(0)

        expert_info = experts[cluster_id]
        expert = expert_info["model"]
        meta_mean = expert_info["meta_mean"]
        meta_std = np.where(expert_info["meta_std"] < 1e-6, 1.0, expert_info["meta_std"])
        residual_summary = expert_info.get("residual_summary", {})

        meta_std_norm = ((meta_raw - meta_mean) / meta_std).astype(np.float32)
        meta_t = torch.from_numpy(meta_std_norm).float().unsqueeze(0).to(device)

        h_hat, meta_hat = expert(z_feat.unsqueeze(0), meta=meta_t, return_meta=True)
        h_hat = h_hat.squeeze(0)
        if meta_hat is not None:
            meta_hat = meta_hat.squeeze(0)

        diff_h = h_hat - h_true
        h_mse = torch.mean(diff_h ** 2).item()
        h_mae = torch.mean(torch.abs(diff_h)).item()

        if meta_hat is not None:
            diff_meta = meta_hat - meta_t.squeeze(0)
            meta_mse = torch.mean(diff_meta ** 2).item()
            meta_mae = torch.mean(torch.abs(diff_meta)).item()
        else:
            meta_mse = 0.0
            meta_mae = 0.0

        h_mse_norm = normalize_by_cluster_reference(h_mse, residual_summary.get("h_mse_p95", None))
        meta_mse_norm = normalize_by_cluster_reference(meta_mse, residual_summary.get("meta_mse_p95", None))
        total_from_train = (
            float(getattr(cfg, "h_loss_weight", 1.0)) * h_mse_norm +
            float(getattr(cfg, "missing_loss_weight", 0.35)) * meta_mse_norm
        )

        all_rows.append({
            "flight": str(r["flight"]),
            "t_start": float(r["t_start"]),
            "t_end": float(r["t_end"]),
            "cluster": cluster_id,
            "h_mse_residual": float(h_mse),
            "h_mae_residual": float(h_mae),
            "meta_mse_residual": float(meta_mse),
            "meta_mae_residual": float(meta_mae),
            "h_mse_norm": float(h_mse_norm),
            "meta_mse_norm": float(meta_mse_norm),
            "train_weighted_score": float(total_from_train),
            "num_events_raw": extra["num_events_raw"],
            "num_events_used": extra["num_events_used"],
            "num_active_sensors": extra["num_active_sensors"],
            "sensor_coverage_ratio": extra["sensor_coverage_ratio"],
            "window_duration": extra["window_duration"],
            "mean_event_gap": extra["mean_event_gap"],
            "max_event_gap": extra["max_event_gap"],
            "status": "ok",
            "z_vec": json.dumps(z_feat.detach().cpu().numpy().astype(float).tolist(), ensure_ascii=False),
        })

    if len(all_rows) == 0:
        raise RuntimeError("No residual rows generated.")

    result_df = pd.DataFrame(all_rows)
    result_df = result_df.sort_values(["flight", "t_start"], kind="mergesort").reset_index(drop=True)

    summary_rows = []
    flight_outputs = []

    for flight, g in result_df.groupby("flight"):
        g = g.sort_values("t_start", kind="mergesort").reset_index(drop=True)

        ok_mask = g["status"].eq("ok").to_numpy()
        if ok_mask.sum() == 0:
            print(f"[WARN] {flight}: no valid expert residual rows.")
            out_csv = OUT_DIR / f"failure__{flight}__residual.csv"
            g.to_csv(out_csv, index=False, encoding="utf-8-sig")
            continue

        g_ok = g.loc[ok_mask].copy().reset_index(drop=True)

        z_mat = np.stack(g_ok["z_vec"].map(json.loads).apply(np.asarray).to_list(), axis=0).astype(np.float32)
        if len(z_mat) >= 2:
            jump = np.linalg.norm(z_mat[1:] - z_mat[:-1], axis=1)
            jump = np.concatenate([[0.0], jump], axis=0)
        else:
            jump = np.zeros(len(z_mat), dtype=np.float32)

        jump_norm = robust_abs_zscore(jump)
        missing_raw = g_ok["meta_mse_norm"].to_numpy(dtype=float)
        h_raw = g_ok["h_mse_norm"].to_numpy(dtype=float)

        final_score = (
            float(getattr(cfg, "score_weight_h", 1.0)) * h_raw +
            float(getattr(cfg, "score_weight_meta", 0.70)) * missing_raw +
            float(getattr(cfg, "score_weight_jump", 0.45)) * jump_norm
        )
        final_score_ema = ema_smooth(final_score, alpha=float(getattr(cfg, "score_ema_alpha", 0.35)))

        g_ok["jump_l2"] = jump
        g_ok["jump_norm"] = jump_norm
        g_ok["final_score"] = final_score
        g_ok["final_score_ema"] = final_score_ema

        g.loc[g_ok.index, "jump_l2"] = g_ok["jump_l2"].to_numpy()
        g.loc[g_ok.index, "jump_norm"] = g_ok["jump_norm"].to_numpy()
        g.loc[g_ok.index, "final_score"] = g_ok["final_score"].to_numpy()
        g.loc[g_ok.index, "final_score_ema"] = g_ok["final_score_ema"].to_numpy()

        out_csv = OUT_DIR / f"failure__{flight}__residual.csv"
        g.to_csv(out_csv, index=False, encoding="utf-8-sig")
        flight_outputs.append(g)

        t_start = g_ok["t_start"].to_numpy(dtype=float)
        t_end = g_ok["t_end"].to_numpy(dtype=float)
        t_mid = (t_start + t_end) / 2.0
        labels = g_ok["cluster"].to_numpy(dtype=int)

        label_df, label_path = load_failure_label_csv(LABEL_DIR, flight)

        save_residual_timeline_plot(
            t_mid=t_mid,
            score_a=g_ok["h_mse_residual"].to_numpy(dtype=float),
            score_b=g_ok["meta_mse_residual"].to_numpy(dtype=float),
            label_df=label_df,
            out_path=OUT_DIR / f"failure__{flight}__residual_timeline.png",
            title=f"failure | {flight} | expert residuals",
            label_a="h MSE residual",
            label_b="meta MSE residual",
            ylabel="residual",
        )

        save_score_with_cluster_plot(
            t_start=t_start,
            t_end=t_end,
            t_mid=t_mid,
            score=g_ok["final_score_ema"].to_numpy(dtype=float),
            labels=labels,
            label_df=label_df,
            out_path=OUT_DIR / f"failure__{flight}__final_score_with_cluster.png",
            title=f"failure | {flight} | final anomaly score + cluster timeline",
            score_label="final score (EMA)",
        )

        save_residual_timeline_plot(
            t_mid=t_mid,
            score_a=g_ok["final_score"].to_numpy(dtype=float),
            score_b=g_ok["final_score_ema"].to_numpy(dtype=float),
            label_df=label_df,
            out_path=OUT_DIR / f"failure__{flight}__final_score_timeline.png",
            title=f"failure | {flight} | final anomaly score",
            label_a="final score",
            label_b="final score (EMA)",
            ylabel="score",
        )

        summary_rows.append({
            "flight": flight,
            "num_windows": int(len(g)),
            "num_ok": int(ok_mask.sum()),
            "h_mse_mean": float(np.nanmean(g_ok["h_mse_residual"].to_numpy(dtype=float))),
            "h_mse_max": float(np.nanmax(g_ok["h_mse_residual"].to_numpy(dtype=float))),
            "meta_mse_mean": float(np.nanmean(g_ok["meta_mse_residual"].to_numpy(dtype=float))),
            "meta_mse_max": float(np.nanmax(g_ok["meta_mse_residual"].to_numpy(dtype=float))),
            "final_score_mean": float(np.nanmean(g_ok["final_score"].to_numpy(dtype=float))),
            "final_score_max": float(np.nanmax(g_ok["final_score"].to_numpy(dtype=float))),
            "final_score_ema_max": float(np.nanmax(g_ok["final_score_ema"].to_numpy(dtype=float))),
            "has_label_file": bool(label_df is not None),
            "label_file": str(label_path),
        })

        print(f"[OK] failure flight done: {flight}")

    if len(flight_outputs) > 0:
        all_out = pd.concat(flight_outputs, ignore_index=True)
    else:
        all_out = result_df.copy()

    all_out.to_csv(OUT_DIR / "all_failure_window_residuals.csv", index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "failure_residual_summary.csv", index=False, encoding="utf-8-sig")
    save_json(
        {
            "patch_index_failure": str(PATCH_INDEX_FAILURE),
            "cluster_dir": str(CLUSTER_DIR),
            "pretrained_ckpt": str(PRETRAIN_CKPT),
            "expert_dir": str(EXPERT_DIR),
            "label_dir": str(LABEL_DIR),
            "output_dir": str(OUT_DIR),
            "num_failure_windows_matched": int(len(merged)),
            "num_failure_flights": int(result_df["flight"].nunique()),
            "loaded_expert_ids": sorted([int(k) for k in experts.keys()]),
            "score_weight_h": float(getattr(cfg, "score_weight_h", 1.0)),
            "score_weight_meta": float(getattr(cfg, "score_weight_meta", 0.70)),
            "score_weight_jump": float(getattr(cfg, "score_weight_jump", 0.45)),
            "score_ema_alpha": float(getattr(cfg, "score_ema_alpha", 0.35)),
        },
        OUT_DIR / "run_info.json",
    )

    print("[OK] all failure residual results saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
