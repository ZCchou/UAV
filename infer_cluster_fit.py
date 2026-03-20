from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from config import Config
from utils.io import ensure_dir
from models.model import PhaseDiscoveryModel

import matplotlib.pyplot as plt


def _save_timeline_plot(t_start, t_end, labels, out_path: Path, title: str):
    t_start = np.asarray(t_start, dtype=float)
    t_end = np.asarray(t_end, dtype=float)
    labels = np.asarray(labels, dtype=int)

    def label_to_color(lab: int):
        if lab == -1:
            return (0.7, 0.7, 0.7, 1.0)
        cmap = plt.get_cmap("tab20")
        return cmap(lab % 20)

    fig = plt.figure(figsize=(14, 2.5))
    ax = plt.gca()

    y0, h = 0.0, 1.0
    for a, b, lab in zip(t_start, t_end, labels):
        ax.add_patch(
            plt.Rectangle(
                (a, y0),
                max(1e-6, b - a),
                h,
                color=label_to_color(int(lab)),
                linewidth=0
            )
        )

    ax.set_xlim(float(t_start.min()), float(t_end.max()))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("t (relative seconds)")
    ax.set_title(title)
    ax.grid(True, axis="x", linewidth=0.3)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _save_embedding_plot(Z, labels, out_path: Path, title: str, method: str = "pca"):
    Z = np.asarray(Z, dtype=float)
    labels = np.asarray(labels, dtype=int)

    if method.lower() == "umap":
        try:
            import umap
            emb = umap.UMAP(
                n_neighbors=15,
                min_dist=0.1,
                metric="euclidean",
                random_state=0,
            ).fit_transform(Z)
        except Exception:
            from sklearn.decomposition import PCA
            emb = PCA(n_components=2, random_state=0).fit_transform(Z)
            method = "pca"
    else:
        from sklearn.decomposition import PCA
        emb = PCA(n_components=2, random_state=0).fit_transform(Z)

    fig = plt.figure(figsize=(7, 6))
    ax = plt.gca()

    cmap = plt.get_cmap("tab20")
    colors = []
    for lab in labels:
        if lab == -1:
            colors.append((0.7, 0.7, 0.7, 1.0))
        else:
            colors.append(cmap(int(lab) % 20))

    ax.scatter(emb[:, 0], emb[:, 1], s=12, c=colors)
    ax.set_title(f"{title} ({method.upper()} 2D)")
    ax.set_xlabel("dim-1")
    ax.set_ylabel("dim-2")
    ax.grid(True, linewidth=0.3)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def infer_num_sensors_from_index(patch_index_csv: Path) -> int:
    df = pd.read_csv(patch_index_csv)
    p = str(df.iloc[0]["npz_path"])
    data = np.load(p)
    return int(data["X"].shape[1])


def load_model(cfg: Config, ckpt_path: Path, num_sensors: int, device):
    model = PhaseDiscoveryModel(
        num_sensors=num_sensors,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        ff_dim=cfg.ff_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        time_hidden=cfg.time_mlp_hidden,
        value_hidden=cfg.value_mlp_hidden,
        use_value_normalization=cfg.use_sensor_value_normalization,
        norm_eps=cfg.sensor_norm_eps,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=False)

    if cfg.use_sensor_value_normalization:
        sensor_mean = ckpt.get("sensor_mean", None)
        sensor_std = ckpt.get("sensor_std", None)
        if sensor_mean is not None and sensor_std is not None:
            model.set_normalization_stats(
                torch.as_tensor(sensor_mean, dtype=torch.float32),
                torch.as_tensor(sensor_std, dtype=torch.float32),
            )

    model.eval()
    return model


def deterministic_subsample(dt, sensor, value, max_events_per_patch: int):
    """
    推理阶段不要随机采样，改成确定性均匀采样。
    """
    E = dt.shape[0]
    if E <= max_events_per_patch:
        return dt, sensor, value

    idx = np.linspace(0, E - 1, num=max_events_per_patch, dtype=np.int64)
    return dt[idx], sensor[idx], value[idx]


def smooth_labels_majority(labels: np.ndarray, k: int = 5) -> np.ndarray:
    if k <= 1:
        return labels

    labels = np.asarray(labels, dtype=int)
    out = labels.copy()
    half = int(k) // 2

    for i in range(len(labels)):
        l = max(0, i - half)
        r = min(len(labels), i + half + 1)
        window = labels[l:r]
        vals, cnts = np.unique(window, return_counts=True)
        out[i] = vals[np.argmax(cnts)]
    return out


def merge_short_runs(labels: np.ndarray, min_run_length: int = 3) -> np.ndarray:
    """
    把特别短的片段合并到相邻长片段，增强“连续阶段”效果。
    """
    labels = np.asarray(labels, dtype=int).copy()
    if len(labels) == 0 or min_run_length <= 1:
        return labels

    n = len(labels)
    changed = True
    while changed:
        changed = False
        start = 0
        while start < n:
            end = start + 1
            while end < n and labels[end] == labels[start]:
                end += 1

            run_len = end - start
            if run_len < min_run_length:
                left_lab = labels[start - 1] if start - 1 >= 0 else None
                right_lab = labels[end] if end < n else None

                if left_lab is None and right_lab is None:
                    pass
                elif left_lab is None:
                    labels[start:end] = right_lab
                    changed = True
                elif right_lab is None:
                    labels[start:end] = left_lab
                    changed = True
                else:
                    left_len = 0
                    i = start - 1
                    while i >= 0 and labels[i] == left_lab:
                        left_len += 1
                        i -= 1

                    right_len = 0
                    i = end
                    while i < n and labels[i] == right_lab:
                        right_len += 1
                        i += 1

                    if left_len >= right_len:
                        labels[start:end] = left_lab
                    else:
                        labels[start:end] = right_lab
                    changed = True

            start = end

    return labels


def build_flight_event_tensors(g: pd.DataFrame, cfg: Config):
    """
    把一个 flight 的全部窗口一次性整理成：
      dt_t, sensor_t, value_t, event_mask_t, win_mask_t, win_meta
    供整条 flight 一次性编码。
    """
    per_win = []
    win_meta = []

    for _, r in g.iterrows():
        data = np.load(str(r["npz_path"]))
        t = data["t"].astype(np.float32)
        X = data["X"].astype(np.float32)
        M = data["mask"].astype(np.uint8)

        idx_l, idx_d = np.where(M == 1)
        if idx_l.size == 0:
            continue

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
            max_events_per_patch=cfg.max_events_per_patch,
        )

        per_win.append((dt, sensor, value))
        win_meta.append((float(r["t_start"]), float(r["t_end"])))

    if len(per_win) == 0:
        return None

    S = len(per_win)
    Emax = max(len(x[0]) for x in per_win)

    dt_t = np.zeros((1, S, Emax), dtype=np.float32)
    sensor_t = np.zeros((1, S, Emax), dtype=np.int64)
    value_t = np.zeros((1, S, Emax), dtype=np.float32)
    event_mask_t = np.zeros((1, S, Emax), dtype=np.bool_)
    win_mask_t = np.ones((1, S), dtype=np.bool_)

    for s, (dt, sensor, value) in enumerate(per_win):
        e = len(dt)
        dt_t[0, s, :e] = dt
        sensor_t[0, s, :e] = sensor
        value_t[0, s, :e] = value
        event_mask_t[0, s, :e] = True

    return dt_t, sensor_t, value_t, event_mask_t, win_mask_t, win_meta


def encode_flights(idx_df: pd.DataFrame, cfg: Config, model, device, split_name: str):
    """
    对一个索引表中的所有 flight 编码，返回：
      flight_embeddings: dict[(split, flight)] = {"Z":..., "win_meta":...}
      z_list: 所有窗口 embedding 列表
      meta_list: [(split, flight, local_idx), ...]
    """
    flight_embeddings = {}
    z_list = []
    meta_list = []

    grouped = idx_df.groupby("flight")
    for flight, g in tqdm(grouped, desc=f"encode {split_name} flights"):
        built = build_flight_event_tensors(g, cfg)
        if built is None:
            continue

        dt_t, sensor_t, value_t, event_mask_t, win_mask_t, win_meta = built

        dt_t = torch.from_numpy(dt_t).float().to(device)
        sensor_t = torch.from_numpy(sensor_t).long().to(device)
        value_t = torch.from_numpy(value_t).float().to(device)
        event_mask_t = torch.from_numpy(event_mask_t).bool().to(device)
        win_mask_t = torch.from_numpy(win_mask_t).bool().to(device)

        with torch.no_grad():
            h = model.tokenizer(dt_t, sensor_t, value_t, event_mask_t)  # (1,S,D)
            z = model.encoder(h, win_mask=win_mask_t)  # (1,S,D)

        Z = z.squeeze(0).cpu().numpy()  # (S,D)

        if Z.shape[0] < 2:
            continue

        key = (split_name, flight)
        flight_embeddings[key] = {
            "split": split_name,
            "flight": flight,
            "Z": Z,
            "win_meta": win_meta,
        }

        for i in range(Z.shape[0]):
            z_list.append(Z[i])
            meta_list.append((split_name, flight, i))

    return flight_embeddings, z_list, meta_list


def cluster_single_flight(Z: np.ndarray, cfg: Config):
    """
    单个 flight 内部独立聚类：
    - 不跨文件
    - 当前文件自己的窗口既用于 fit，也用于 predict
    """
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans

    Z = np.asarray(Z, dtype=np.float32)
    n_windows = Z.shape[0]

    if n_windows < 2:
        raise ValueError("A flight must contain at least 2 windows for clustering.")

    n_clusters = min(int(cfg.global_num_clusters), int(n_windows))
    if n_clusters < 2:
        n_clusters = 2 if n_windows >= 2 else 1

    scaler = StandardScaler()
    Z_scaled = scaler.fit_transform(Z)

    clusterer = KMeans(
        n_clusters=n_clusters,
        n_init=cfg.cluster_n_init,
        random_state=cfg.seed,
    )
    labels = clusterer.fit_predict(Z_scaled)

    return labels.astype(int), n_clusters


def relabel_clusters_by_time(labels: np.ndarray, t_start: np.ndarray, t_end: np.ndarray) -> np.ndarray:
    """
    按每个簇在时间轴上的平均位置重新编号：
    最早出现的簇 -> 0
    第二早 -> 1
    ...
    """
    labels = np.asarray(labels, dtype=int)
    t_start = np.asarray(t_start, dtype=float)
    t_end = np.asarray(t_end, dtype=float)

    if len(labels) == 0:
        return labels

    time_center = 0.5 * (t_start + t_end)
    unique_labels = np.unique(labels)

    cluster_time = []
    for lab in unique_labels:
        mask = (labels == lab)
        mean_t = float(np.mean(time_center[mask]))
        cluster_time.append((lab, mean_t))

    cluster_time.sort(key=lambda x: x[1])
    old_to_new = {old_lab: new_lab for new_lab, (old_lab, _) in enumerate(cluster_time)}

    return np.array([old_to_new[int(lab)] for lab in labels], dtype=int)


def main():
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    normal_index_csv = Path(r"processed/wide_flights_patches/patch_index_no_failure.csv")
    failure_index_csv = Path(r"processed/wide_flights_patches/patch_index_failure.csv")

    if not normal_index_csv.exists():
        raise FileNotFoundError(f"Normal index not found: {normal_index_csv}")
    if not failure_index_csv.exists():
        raise FileNotFoundError(f"Failure index not found: {failure_index_csv}")

    num_sensors = infer_num_sensors_from_index(normal_index_csv)

    ckpt_path = cfg.out_dir / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No ckpt found: {ckpt_path}")

    model = load_model(cfg, ckpt_path, num_sensors=num_sensors, device=device)

    normal_df = pd.read_csv(normal_index_csv).sort_values(["flight", "t_start"], kind="mergesort")
    failure_df = pd.read_csv(failure_index_csv).sort_values(["flight", "t_start"], kind="mergesort")

    # 目录名保持你最开始版本不变
    out_dir = cfg.out_dir / "clusters_fit_normal_predict_all"
    vis_dir = cfg.out_dir / "clusters_vis_fit_normal_predict_all"
    ensure_dir(out_dir)
    ensure_dir(vis_dir)

    normal_flight_embeddings, _, _ = encode_flights(
        normal_df, cfg, model, device, split_name="no_failure"
    )
    failure_flight_embeddings, _, _ = encode_flights(
        failure_df, cfg, model, device, split_name="failure"
    )

    flight_embeddings = {}
    flight_embeddings.update(normal_flight_embeddings)
    flight_embeddings.update(failure_flight_embeddings)

    if len(flight_embeddings) == 0:
        raise RuntimeError("No valid flight embeddings extracted.")

    for key, item in tqdm(flight_embeddings.items(), desc="cluster flights independently"):
        split_name, flight = key
        Z = item["Z"]
        win_meta = item["win_meta"]

        if Z.shape[0] < 2:
            print(f"[WARN] skip {split_name}/{flight}: less than 2 windows.")
            continue

        labels, actual_k = cluster_single_flight(Z, cfg)

        t_start_arr = np.array([m[0] for m in win_meta], dtype=float)
        t_end_arr = np.array([m[1] for m in win_meta], dtype=float)

        # 让原始聚类标签顺序与时间轴顺序一致
        labels = relabel_clusters_by_time(labels, t_start_arr, t_end_arr)

        labels_s = smooth_labels_majority(labels, k=cfg.cluster_smooth_k)
        labels_s = merge_short_runs(labels_s, min_run_length=cfg.min_run_length)

        # 平滑后再重新按时间编号一次，避免标签编号被打乱
        labels_s = relabel_clusters_by_time(labels_s, t_start_arr, t_end_arr)

        method = f"per_flight_independent_time_ordered_kmeans_k{actual_k}"

        out = pd.DataFrame({
            "split": split_name,
            "flight": flight,
            "t_start": [m[0] for m in win_meta],
            "t_end": [m[1] for m in win_meta],
            "cluster": labels,
            "cluster_smooth": labels_s,
            "method": method,
        })

        safe_name = f"{split_name}__{flight}"
        out_csv = out_dir / f"{safe_name}.csv"
        out.to_csv(out_csv, index=False, encoding="utf-8-sig")

        _save_timeline_plot(
            t_start_arr,
            t_end_arr,
            out["cluster"].to_numpy(),
            vis_dir / f"{safe_name}__timeline_raw.png",
            title=f"{split_name} | {flight} | {method} | raw",
        )
        _save_timeline_plot(
            t_start_arr,
            t_end_arr,
            out["cluster_smooth"].to_numpy(),
            vis_dir / f"{safe_name}__timeline_smooth.png",
            title=f"{split_name} | {flight} | {method} | smooth",
        )
        _save_embedding_plot(
            Z,
            out["cluster"].to_numpy(),
            vis_dir / f"{safe_name}__embed_raw_pca.png",
            title=f"{split_name} | {flight} | {method} | raw",
            method="pca",
        )
        _save_embedding_plot(
            Z,
            out["cluster_smooth"].to_numpy(),
            vis_dir / f"{safe_name}__embed_smooth_pca.png",
            title=f"{split_name} | {flight} | {method} | smooth",
            method="pca",
        )

        print(
            f"[INFO] {split_name}/{flight}: "
            f"windows={Z.shape[0]}, requested_k={cfg.global_num_clusters}, "
            f"actual_k={actual_k}, cluster_counts={np.bincount(labels)}"
        )

    print("[OK] clustering results saved to:", out_dir)
    print("[OK] visualizations saved to:", vis_dir)

if __name__ == "__main__":
    main()