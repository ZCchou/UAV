# -*- coding: utf-8 -*-
from pathlib import Path
from dataclasses import dataclass
from typing import Tuple, Dict, Optional
import json
import math
import random

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

import matplotlib.pyplot as plt

from config import Config
from models.model import PhaseDiscoveryModel
from models.expert_reconstructor import ExpertReconstructor


PATCH_INDEX_NO_FAILURE = Path(r"processed/wide_flights_patches/patch_index_no_failure.csv")
CLUSTER_DIR = Path(r"runs/phase_discovery/clusters_fit_normal_predict_all")
PRETRAIN_CKPT = Path(r"runs/phase_discovery/best.pt")
OUT_DIR = Path(r"runs/phase_discovery/multi_expert_reconstruct")


@dataclass
class ExpertTrainConfig:
    batch_size: int
    num_epochs: int
    lr: float
    weight_decay: float
    val_ratio: float
    seed: int
    grad_clip: float

    min_samples_per_cluster: int
    hidden_dim: int
    dropout: float

    reconstruct_target: str
    use_huber_loss: bool
    freeze_backbone: bool

    use_missing_features: bool
    h_loss_weight: float
    missing_loss_weight: float

    early_stop_patience: int
    early_stop_min_delta: float

    @classmethod
    def from_config(cls, cfg: Config):
        return cls(
            batch_size=cfg.batch_size,
            num_epochs=cfg.num_epochs,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            val_ratio=getattr(cfg, "val_ratio", 0.1),
            seed=cfg.seed,
            grad_clip=cfg.grad_clip,
            min_samples_per_cluster=getattr(cfg, "min_samples_per_cluster", 50),
            hidden_dim=getattr(cfg, "reconstruct_hidden_dim", 256),
            dropout=cfg.dropout,
            reconstruct_target=getattr(cfg, "reconstruct_target", "h_plus_missing"),
            use_huber_loss=getattr(cfg, "use_huber_loss", False),
            freeze_backbone=getattr(cfg, "freeze_backbone", True),
            use_missing_features=getattr(cfg, "use_missing_features", True),
            h_loss_weight=float(getattr(cfg, "h_loss_weight", 1.0)),
            missing_loss_weight=float(getattr(cfg, "missing_loss_weight", 0.35)),
            early_stop_patience=getattr(cfg, "early_stop_patience", 8),
            early_stop_min_delta=getattr(cfg, "early_stop_min_delta", 1e-4),
        )


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path: Path):
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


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


def parse_cluster_stem(cluster_stem: str) -> Tuple[str, str]:
    if "__" not in cluster_stem:
        return "unknown", cluster_stem
    split_name, flight_name = cluster_stem.split("__", 1)
    return split_name, flight_name


def read_cluster_dir(cluster_dir: Path) -> pd.DataFrame:
    rows = []

    cluster_files = sorted(cluster_dir.glob("*.csv"))
    if len(cluster_files) == 0:
        raise FileNotFoundError(f"No cluster csv found in: {cluster_dir}")

    for p in cluster_files:
        split_name, flight_name = parse_cluster_stem(p.stem)
        if split_name != "no_failure":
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
        raise RuntimeError("No no_failure cluster csv found for training.")

    all_df = pd.concat(rows, ignore_index=True)
    all_df = all_df.dropna(subset=["t_start", "t_end", "cluster_smooth"]).copy()
    all_df["cluster_smooth"] = all_df["cluster_smooth"].astype(int)
    return all_df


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

    dt, sensor, value = deterministic_subsample(
        dt,
        sensor,
        value,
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

    meta = compute_window_missing_features(
        t=t,
        X=X,
        M=M,
        dt_used=dt,
        sensor_used=sensor,
        num_sensors=num_sensors,
        max_events_per_patch=max_events_per_patch,
    )

    return dt_t, sensor_t, value_t, event_mask_t, win_mask_t, meta


@torch.no_grad()
def build_training_table(
    cfg: Config,
    train_cfg: ExpertTrainConfig,
    patch_index_csv: Path,
    cluster_dir: Path,
    backbone_ckpt: Path,
    device,
):
    patch_df = pd.read_csv(patch_index_csv)
    patch_df = clean_columns(patch_df)
    patch_df["t_start"] = pd.to_numeric(patch_df["t_start"], errors="coerce")
    patch_df["t_end"] = pd.to_numeric(patch_df["t_end"], errors="coerce")

    cluster_df = read_cluster_dir(cluster_dir)

    merge_cols = ["flight", "t_start", "t_end"]
    merged = patch_df.merge(
        cluster_df[["flight", "t_start", "t_end", "cluster_smooth"]],
        on=merge_cols,
        how="inner",
    )

    if len(merged) == 0:
        raise RuntimeError(
            "patch_index_no_failure.csv 与聚类结果没有匹配到任何窗口。"
            "请检查 flight / t_start / t_end 是否一致。"
        )

    num_sensors = infer_num_sensors_from_index(patch_index_csv)
    backbone = load_backbone(cfg, backbone_ckpt, num_sensors=num_sensors, device=device)

    if train_cfg.freeze_backbone:
        for p in backbone.parameters():
            p.requires_grad = False

    samples = []

    for _, r in tqdm(merged.iterrows(), total=len(merged), desc="extract h/z/meta"):
        built = build_single_window_tensors(
            npz_path=str(r["npz_path"]),
            max_events_per_patch=cfg.max_events_per_patch,
            num_sensors=num_sensors,
        )
        if built is None:
            continue

        dt_t, sensor_t, value_t, event_mask_t, win_mask_t, meta_np = built

        dt_t = torch.from_numpy(dt_t).float().to(device)
        sensor_t = torch.from_numpy(sensor_t).long().to(device)
        value_t = torch.from_numpy(value_t).float().to(device)
        event_mask_t = torch.from_numpy(event_mask_t).bool().to(device)
        win_mask_t = torch.from_numpy(win_mask_t).bool().to(device)

        h, z = backbone.encode_windows(dt_t, sensor_t, value_t, event_mask_t, win_mask_t)

        h_np = h.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
        z_np = z.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)

        samples.append({
            "flight": str(r["flight"]),
            "t_start": float(r["t_start"]),
            "t_end": float(r["t_end"]),
            "cluster": int(r["cluster_smooth"]),
            "h": h_np,
            "z": z_np,
            "meta": meta_np.astype(np.float32),
        })

    if len(samples) == 0:
        raise RuntimeError("No valid samples extracted for expert training.")

    return samples, num_sensors


class ExpertFeatureDataset(Dataset):
    def __init__(self, X: np.ndarray, META: np.ndarray, Y_H: np.ndarray, Y_META: Optional[np.ndarray]):
        self.X = torch.from_numpy(X).float()
        self.META = torch.from_numpy(META).float()
        self.Y_H = torch.from_numpy(Y_H).float()
        self.Y_META = None if Y_META is None else torch.from_numpy(Y_META).float()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        item = {
            "x": self.X[idx],
            "meta": self.META[idx],
            "y_h": self.Y_H[idx],
        }
        if self.Y_META is not None:
            item["y_meta"] = self.Y_META[idx]
        return item


def save_loss_curve(history, out_path: Path, title: str):
    if len(history) == 0:
        return

    epochs = [int(x["epoch"]) for x in history]
    train_losses = [float(x["train_loss"]) for x in history]
    val_losses = [float(x["val_loss"]) for x in history]

    fig = plt.figure(figsize=(8, 5))
    ax = plt.gca()
    ax.plot(epochs, train_losses, label="train_loss", linewidth=1.5)
    ax.plot(epochs, val_losses, label="val_loss", linewidth=1.5)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(True, linewidth=0.3, alpha=0.7)
    ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


@torch.no_grad()
def collect_residuals(model, loader, device, train_cfg: ExpertTrainConfig):
    model.eval()

    rows = []
    for batch_idx, batch in enumerate(loader):
        x = batch["x"].to(device)
        meta = batch["meta"].to(device)
        y_h = batch["y_h"].to(device)
        y_meta = batch.get("y_meta", None)
        if y_meta is not None:
            y_meta = y_meta.to(device)

        h_hat, meta_hat = model(x, meta=meta, return_meta=True)
        diff_h = h_hat - y_h

        h_mse_each = torch.mean(diff_h ** 2, dim=1).detach().cpu().numpy()
        h_mae_each = torch.mean(torch.abs(diff_h), dim=1).detach().cpu().numpy()

        if y_meta is not None and meta_hat is not None:
            diff_meta = meta_hat - y_meta
            meta_mse_each = torch.mean(diff_meta ** 2, dim=1).detach().cpu().numpy()
            meta_mae_each = torch.mean(torch.abs(diff_meta), dim=1).detach().cpu().numpy()
        else:
            meta_mse_each = np.zeros(len(h_mse_each), dtype=np.float32)
            meta_mae_each = np.zeros(len(h_mse_each), dtype=np.float32)

        total_each = (
            train_cfg.h_loss_weight * h_mse_each +
            train_cfg.missing_loss_weight * meta_mse_each
        )

        for i in range(len(h_mse_each)):
            rows.append({
                "batch_idx": int(batch_idx),
                "sample_in_batch": int(i),
                "h_mse_residual": float(h_mse_each[i]),
                "h_mae_residual": float(h_mae_each[i]),
                "meta_mse_residual": float(meta_mse_each[i]),
                "meta_mae_residual": float(meta_mae_each[i]),
                "total_residual": float(total_each[i]),
            })

    return pd.DataFrame(rows)


def save_residual_histogram(residual_df: pd.DataFrame, out_path: Path, title: str):
    if residual_df is None or len(residual_df) == 0:
        return

    total = pd.to_numeric(residual_df["total_residual"], errors="coerce").to_numpy(dtype=float)
    h_mse = pd.to_numeric(residual_df["h_mse_residual"], errors="coerce").to_numpy(dtype=float)
    meta_mse = pd.to_numeric(residual_df["meta_mse_residual"], errors="coerce").to_numpy(dtype=float)

    total = total[np.isfinite(total)]
    h_mse = h_mse[np.isfinite(h_mse)]
    meta_mse = meta_mse[np.isfinite(meta_mse)]

    if len(total) == 0 and len(h_mse) == 0 and len(meta_mse) == 0:
        return

    fig = plt.figure(figsize=(8, 5))
    ax = plt.gca()

    if len(total) > 0:
        ax.hist(total, bins=40, alpha=0.60, label="total residual", density=False)
    if len(h_mse) > 0:
        ax.hist(h_mse, bins=40, alpha=0.45, label="h MSE residual", density=False)
    if len(meta_mse) > 0:
        ax.hist(meta_mse, bins=40, alpha=0.45, label="meta MSE residual", density=False)

    ax.set_xlabel("residual")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.grid(True, linewidth=0.3, alpha=0.7)
    ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def run_one_epoch(model, loader, optimizer, device, loss_fn, grad_clip: float, train: bool, train_cfg: ExpertTrainConfig, desc: str = ""):
    if train:
        model.train()
    else:
        model.eval()

    losses = []
    loss_h_list = []
    loss_meta_list = []
    pbar = tqdm(loader, desc=desc, leave=False)

    for batch in pbar:
        x = batch["x"].to(device)
        meta = batch["meta"].to(device)
        y_h = batch["y_h"].to(device)
        y_meta = batch.get("y_meta", None)
        if y_meta is not None:
            y_meta = y_meta.to(device)

        with torch.set_grad_enabled(train):
            h_hat, meta_hat = model(x, meta=meta, return_meta=True)
            loss_h = loss_fn(h_hat, y_h)

            if y_meta is not None and meta_hat is not None:
                loss_meta = loss_fn(meta_hat, y_meta)
            else:
                loss_meta = torch.tensor(0.0, device=device)

            loss = train_cfg.h_loss_weight * loss_h + train_cfg.missing_loss_weight * loss_meta

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        losses.append(float(loss.item()))
        loss_h_list.append(float(loss_h.item()))
        loss_meta_list.append(float(loss_meta.item()))
        avg_loss = float(np.mean(losses)) if len(losses) > 0 else math.nan
        avg_h = float(np.mean(loss_h_list)) if len(loss_h_list) > 0 else math.nan
        avg_meta = float(np.mean(loss_meta_list)) if len(loss_meta_list) > 0 else math.nan
        pbar.set_postfix(loss=f"{avg_loss:.6f}", h=f"{avg_h:.6f}", meta=f"{avg_meta:.6f}")

    return {
        "loss": float(np.mean(losses)) if len(losses) > 0 else math.nan,
        "loss_h": float(np.mean(loss_h_list)) if len(loss_h_list) > 0 else math.nan,
        "loss_meta": float(np.mean(loss_meta_list)) if len(loss_meta_list) > 0 else math.nan,
    }


def train_one_expert(
    cluster_id: int,
    X: np.ndarray,
    META_IN: np.ndarray,
    Y_H: np.ndarray,
    Y_META: Optional[np.ndarray],
    meta_mean: np.ndarray,
    meta_std: np.ndarray,
    train_cfg: ExpertTrainConfig,
    out_dir: Path,
    device,
):
    ensure_dir(out_dir)

    ds = ExpertFeatureDataset(X, META_IN, Y_H, Y_META)

    if len(ds) < max(10, 2):
        raise ValueError(f"Cluster {cluster_id}: dataset too small: {len(ds)}")

    n_val = max(1, int(len(ds) * train_cfg.val_ratio))
    n_train = len(ds) - n_val
    if n_train <= 0:
        raise ValueError(f"Cluster {cluster_id}: not enough samples after split.")

    train_ds, val_ds = random_split(
        ds,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(train_cfg.seed),
    )

    train_dl = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False, num_workers=0)

    d_model = X.shape[1]
    meta_dim = META_IN.shape[1]
    model = ExpertReconstructor(
        d_model=d_model,
        meta_dim=meta_dim,
        hidden_dim=train_cfg.hidden_dim,
        dropout=train_cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )

    loss_fn = nn.SmoothL1Loss() if train_cfg.use_huber_loss else nn.MSELoss()

    history = []
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    patience_counter = 0

    for epoch in range(train_cfg.num_epochs):
        train_metrics = run_one_epoch(
            model=model,
            loader=train_dl,
            optimizer=optimizer,
            device=device,
            loss_fn=loss_fn,
            grad_clip=train_cfg.grad_clip,
            train=True,
            train_cfg=train_cfg,
            desc=f"expert {cluster_id} train {epoch + 1}/{train_cfg.num_epochs}",
        )

        val_metrics = run_one_epoch(
            model=model,
            loader=val_dl,
            optimizer=optimizer,
            device=device,
            loss_fn=loss_fn,
            grad_clip=train_cfg.grad_clip,
            train=False,
            train_cfg=train_cfg,
            desc=f"expert {cluster_id} valid {epoch + 1}/{train_cfg.num_epochs}",
        )

        rec = {
            "epoch": epoch + 1,
            "train_loss": train_metrics["loss"],
            "train_loss_h": train_metrics["loss_h"],
            "train_loss_meta": train_metrics["loss_meta"],
            "val_loss": val_metrics["loss"],
            "val_loss_h": val_metrics["loss_h"],
            "val_loss_meta": val_metrics["loss_meta"],
        }
        history.append(rec)

        print(
            f"[Expert {cluster_id}] "
            f"epoch={epoch + 1}/{train_cfg.num_epochs} "
            f"train_loss={train_metrics['loss']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"best_val={best_val:.6f}"
        )

        last_state = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "val_loss": val_metrics["loss"],
            "cluster_id": cluster_id,
            "d_model": d_model,
            "meta_dim": meta_dim,
            "hidden_dim": train_cfg.hidden_dim,
            "dropout": train_cfg.dropout,
            "meta_mean": meta_mean.astype(np.float32),
            "meta_std": meta_std.astype(np.float32),
        }
        torch.save(last_state, out_dir / "last.pt")

        if val_metrics["loss"] < best_val - train_cfg.early_stop_min_delta:
            best_val = val_metrics["loss"]
            best_epoch = epoch + 1
            patience_counter = 0

            best_state = {
                "epoch": best_epoch,
                "model": model.state_dict(),
                "best_val_loss": best_val,
                "cluster_id": cluster_id,
                "d_model": d_model,
                "meta_dim": meta_dim,
                "hidden_dim": train_cfg.hidden_dim,
                "dropout": train_cfg.dropout,
                "meta_mean": meta_mean.astype(np.float32),
                "meta_std": meta_std.astype(np.float32),
            }
            torch.save(best_state, out_dir / "best.pt")
            print(f"[INFO] Expert {cluster_id}: best model updated at epoch {best_epoch}")
        else:
            patience_counter += 1
            print(
                f"[INFO] Expert {cluster_id}: "
                f"early-stop counter {patience_counter}/{train_cfg.early_stop_patience}"
            )

            if patience_counter >= train_cfg.early_stop_patience:
                print(
                    f"[EARLY STOP] Expert {cluster_id}: stop at epoch {epoch + 1}, "
                    f"best_epoch={best_epoch}, best_val_loss={best_val:.6f}"
                )
                break

    if best_state is None:
        raise RuntimeError(f"Cluster {cluster_id}: best_state is None.")

    save_json(history, out_dir / "history.json")
    save_loss_curve(
        history,
        out_path=out_dir / "loss_curve.png",
        title=f"Expert {cluster_id} Loss Curve",
    )

    best_model = ExpertReconstructor(
        d_model=d_model,
        meta_dim=meta_dim,
        hidden_dim=train_cfg.hidden_dim,
        dropout=train_cfg.dropout,
    ).to(device)
    best_model.load_state_dict(best_state["model"], strict=True)
    best_model.eval()

    residual_df = collect_residuals(best_model, val_dl, device=device, train_cfg=train_cfg)
    residual_df.to_csv(out_dir / "val_residuals.csv", index=False, encoding="utf-8-sig")

    save_residual_histogram(
        residual_df,
        out_path=out_dir / "val_residual_hist.png",
        title=f"Expert {cluster_id} Validation Residual Histogram",
    )

    residual_summary = {}
    if len(residual_df) > 0:
        def _summary(x):
            x = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
            x = x[np.isfinite(x)]
            return {
                "mean": float(np.mean(x)) if len(x) > 0 else None,
                "std": float(np.std(x)) if len(x) > 0 else None,
                "p95": float(np.percentile(x, 95)) if len(x) > 0 else None,
                "p99": float(np.percentile(x, 99)) if len(x) > 0 else None,
                "max": float(np.max(x)) if len(x) > 0 else None,
            }

        h_stats = _summary(residual_df["h_mse_residual"])
        meta_stats = _summary(residual_df["meta_mse_residual"])
        total_stats = _summary(residual_df["total_residual"])

        residual_summary = {
            "num_val_samples": int(len(residual_df)),
            "h_mse_mean": h_stats["mean"],
            "h_mse_std": h_stats["std"],
            "h_mse_p95": h_stats["p95"],
            "h_mse_p99": h_stats["p99"],
            "h_mse_max": h_stats["max"],
            "meta_mse_mean": meta_stats["mean"],
            "meta_mse_std": meta_stats["std"],
            "meta_mse_p95": meta_stats["p95"],
            "meta_mse_p99": meta_stats["p99"],
            "meta_mse_max": meta_stats["max"],
            "total_mean": total_stats["mean"],
            "total_std": total_stats["std"],
            "total_p95": total_stats["p95"],
            "total_p99": total_stats["p99"],
            "total_max": total_stats["max"],
        }

    save_json(residual_summary, out_dir / "val_residual_summary.json")

    summary = {
        "cluster_id": cluster_id,
        "num_samples": int(len(ds)),
        "num_train": int(n_train),
        "num_val": int(n_val),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "d_model": int(d_model),
        "meta_dim": int(meta_dim),
        "stopped_epoch": int(history[-1]["epoch"]) if len(history) > 0 else -1,
        "early_stop_patience": int(train_cfg.early_stop_patience),
        "early_stop_min_delta": float(train_cfg.early_stop_min_delta),
        "h_loss_weight": float(train_cfg.h_loss_weight),
        "missing_loss_weight": float(train_cfg.missing_loss_weight),
        "val_residual_hist_png": str(out_dir / "val_residual_hist.png"),
        "val_residual_csv": str(out_dir / "val_residuals.csv"),
    }
    save_json(summary, out_dir / "summary.json")

    return summary


def main():
    cfg = Config()
    train_cfg = ExpertTrainConfig.from_config(cfg)

    ensure_dir(OUT_DIR)
    set_seed(train_cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[INFO] patch index (normal) :", PATCH_INDEX_NO_FAILURE)
    print("[INFO] cluster dir         :", CLUSTER_DIR)
    print("[INFO] pretrained ckpt     :", PRETRAIN_CKPT)
    print("[INFO] output dir          :", OUT_DIR)

    if not PATCH_INDEX_NO_FAILURE.exists():
        raise FileNotFoundError(f"Not found: {PATCH_INDEX_NO_FAILURE}")
    if not CLUSTER_DIR.exists():
        raise FileNotFoundError(f"Not found: {CLUSTER_DIR}")
    if not PRETRAIN_CKPT.exists():
        raise FileNotFoundError(f"Not found: {PRETRAIN_CKPT}")

    samples, num_sensors = build_training_table(
        cfg=cfg,
        train_cfg=train_cfg,
        patch_index_csv=PATCH_INDEX_NO_FAILURE,
        cluster_dir=CLUSTER_DIR,
        backbone_ckpt=PRETRAIN_CKPT,
        device=device,
    )

    stat_rows = []
    for s in samples:
        stat_rows.append({
            "flight": s["flight"],
            "t_start": s["t_start"],
            "t_end": s["t_end"],
            "cluster": s["cluster"],
        })
    stat_df = pd.DataFrame(stat_rows)

    cluster_counts = stat_df["cluster"].value_counts().sort_index().to_dict()
    print("[INFO] cluster sample counts:", cluster_counts)

    save_json(
        {
            "patch_index_no_failure": str(PATCH_INDEX_NO_FAILURE),
            "cluster_dir": str(CLUSTER_DIR),
            "pretrained_ckpt": str(PRETRAIN_CKPT),
            "output_dir": str(OUT_DIR),
            "num_samples_total": int(len(samples)),
            "num_sensors": int(num_sensors),
            "cluster_counts": {str(k): int(v) for k, v in cluster_counts.items()},
            "expert_train_cfg": train_cfg.__dict__,
        },
        OUT_DIR / "run_config.json",
    )

    cluster_to_X: Dict[int, list] = {}
    cluster_to_META: Dict[int, list] = {}
    cluster_to_Y_H: Dict[int, list] = {}

    for s in samples:
        c = int(s["cluster"])
        if c not in cluster_to_X:
            cluster_to_X[c] = []
            cluster_to_META[c] = []
            cluster_to_Y_H[c] = []

        cluster_to_X[c].append(s["z"])
        cluster_to_META[c].append(s["meta"])
        cluster_to_Y_H[c].append(s["h"])

    expert_summaries = []

    for cluster_id in sorted(cluster_to_X.keys()):
        X = np.stack(cluster_to_X[cluster_id], axis=0).astype(np.float32)
        META = np.stack(cluster_to_META[cluster_id], axis=0).astype(np.float32)
        Y_H = np.stack(cluster_to_Y_H[cluster_id], axis=0).astype(np.float32)

        print(f"\n[INFO] cluster={cluster_id}, num_samples={len(X)}")

        if len(X) < train_cfg.min_samples_per_cluster:
            print(
                f"[SKIP] cluster={cluster_id} samples={len(X)} "
                f"< min_samples_per_cluster={train_cfg.min_samples_per_cluster}"
            )
            expert_summaries.append({
                "cluster_id": int(cluster_id),
                "num_samples": int(len(X)),
                "trained": False,
                "reason": "too_few_samples",
            })
            continue

        meta_mean = META.mean(axis=0).astype(np.float32)
        meta_std = META.std(axis=0).astype(np.float32)
        meta_std = np.where(meta_std < 1e-6, 1.0, meta_std).astype(np.float32)
        META_STD = ((META - meta_mean) / meta_std).astype(np.float32)

        expert_dir = OUT_DIR / f"expert_cluster_{cluster_id}"
        summary = train_one_expert(
            cluster_id=cluster_id,
            X=X,
            META_IN=META_STD,
            Y_H=Y_H,
            Y_META=META_STD if train_cfg.use_missing_features else None,
            meta_mean=meta_mean,
            meta_std=meta_std,
            train_cfg=train_cfg,
            out_dir=expert_dir,
            device=device,
        )
        summary["trained"] = True
        expert_summaries.append(summary)

    save_json(expert_summaries, OUT_DIR / "experts_summary.json")
    print("\n[OK] multi-expert reconstruction training done.")
    print("[OK] outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
