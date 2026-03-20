# -*- coding: utf-8 -*-
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===== 修改 1：改成新的聚类输出目录 =====
CLUSTER_DIR = Path(r"runs\phase_discovery\clusters_per_flight_fit_normal_only")
RAW_WIDE_DIR = Path(r"processed\wide_flights")
# ===== 修改 2：改成新的可视化输出目录 =====
OUT_DIR = Path(r"runs\phase_discovery\cluster_signal_overlay_fit_normal_predict_all")

ONLY_FILES = [
    # "no_failure__carbonZ_2018-07-18-16-37-39_1_no_failure",
    # "failure__carbonZ_2018-10-18-11-04-35_engine_failure_with_emr_traj",
]

FIXED_SIGNALS = [
    ("VFR Altitude", "mavros-vfr_hud:field.altitude"),
    ("Relative Altitude", "mavros-global_position-rel_alt:field.data"),
    ("GPS Altitude", "mavros-global_position-global:field.altitude"),
    ("Ground Speed", "mavros-vfr_hud:field.groundspeed"),
    ("Climb Rate", "mavros-vfr_hud:field.climb"),
    ("Roll", "mavctrl-rpy:field.x"),
    ("Pitch", "mavctrl-rpy:field.y"),
    ("Yaw", "mavctrl-rpy:field.z"),
    ("Throttle", "mavros-vfr_hud:field.throttle"),
    ("Battery Voltage", "mavros-battery:field.voltage"),
    ("Battery Current", "mavros-battery:field.current"),
    ("Engine Failure", "failure_status-engines:field.data"),
]

LOCAL_VX = "mavros-local_position-velocity:field.twist.linear.x"
LOCAL_VY = "mavros-local_position-velocity:field.twist.linear.y"
LOCAL_VZ = "mavros-local_position-velocity:field.twist.linear.z"

# ===== 新增：最小有效点数 =====
MIN_VALID_POINTS = 10

# 可选：是否做插值，仅用于画图更连续
USE_INTERPOLATION_FOR_DISPLAY = True
INTERP_LIMIT = 20  # 最多连续补多少个点

# 图大小
FIG_W = 18
FIG_H_PER_SIGNAL = 2.2
FIG_H_CLUSTER_BAR = 1.2


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


def label_to_color(label: int):
    if int(label) == -1:
        return (0.75, 0.75, 0.75, 1.0)
    cmap = plt.get_cmap("tab20")
    return cmap(int(label) % 20)


def make_relative_time_seconds(series: pd.Series) -> np.ndarray:
    x = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(x)
    if not valid.any():
        raise ValueError("时间列全是 NaN，无法绘图。")

    x = x - x[valid][0]

    max_abs = np.nanmax(np.abs(x))
    if max_abs > 1e12:
        x = x / 1e9
    elif max_abs > 1e9:
        x = x / 1e6
    elif max_abs > 1e6:
        x = x / 1e3
    return x


def read_raw_csv(raw_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_csv)
    df = clean_columns(df)
    return df


def read_cluster_csv(cluster_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(cluster_csv)
    df = clean_columns(df)
    return df


def get_numeric_array(df: pd.DataFrame, col: str):
    if col not in df.columns:
        return None
    arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    return arr


def has_enough_valid_points(arr: np.ndarray, min_points: int = MIN_VALID_POINTS) -> bool:
    return int(np.isfinite(arr).sum()) >= int(min_points)


def maybe_interpolate_for_display(y: np.ndarray) -> np.ndarray:
    """
    仅用于画图显示，不改变原始数据语义。
    """
    if not USE_INTERPOLATION_FOR_DISPLAY:
        return y

    s = pd.Series(y)
    y2 = s.interpolate(
        method="linear",
        limit=INTERP_LIMIT,
        limit_direction="both",
    ).to_numpy(dtype=np.float64)
    return y2


def build_signals(df: pd.DataFrame):
    signals = []

    # 1) 固定原始列
    for show_name, col in FIXED_SIGNALS:
        if col in df.columns:
            y = get_numeric_array(df, col)
            if y is not None and has_enough_valid_points(y):
                signals.append((show_name, y, col))

    # 2) 派生局部速度模长
    vx = get_numeric_array(df, LOCAL_VX)
    vy = get_numeric_array(df, LOCAL_VY)
    vz = get_numeric_array(df, LOCAL_VZ)

    if vx is not None and vy is not None:
        vxy = np.full_like(vx, np.nan, dtype=np.float64)
        valid_xy = np.isfinite(vx) & np.isfinite(vy)
        vxy[valid_xy] = np.sqrt(vx[valid_xy] ** 2 + vy[valid_xy] ** 2)
        if has_enough_valid_points(vxy):
            signals.append(("Local Speed XY", vxy, "derived_xy"))

    if vx is not None and vy is not None and vz is not None:
        vxyz = np.full_like(vx, np.nan, dtype=np.float64)
        valid_xyz = np.isfinite(vx) & np.isfinite(vy) & np.isfinite(vz)
        vxyz[valid_xyz] = np.sqrt(vx[valid_xyz] ** 2 + vy[valid_xyz] ** 2 + vz[valid_xyz] ** 2)
        if has_enough_valid_points(vxyz):
            signals.append(("Local Speed XYZ", vxyz, "derived_xyz"))

    return signals


# ===== 修改 3：新增文件名解析函数 =====
def parse_cluster_stem(cluster_stem: str):
    """
    新的聚类文件名格式：
      no_failure__flight_name
      failure__flight_name

    返回：
      split_name, flight_name
    """
    if "__" not in cluster_stem:
        # 兼容旧格式
        return "unknown", cluster_stem

    split_name, flight_name = cluster_stem.split("__", 1)
    return split_name, flight_name


def plot_one(cluster_csv: Path, raw_csv: Path, out_png: Path):
    cluster_df = read_cluster_csv(cluster_csv)
    raw_df = read_raw_csv(raw_csv)

    split_name, flight_name = parse_cluster_stem(cluster_csv.stem)

    print(f"\n[INFO] cluster file = {cluster_csv}")
    print(f"[INFO] split = {split_name}, flight = {flight_name}")
    print(f"[INFO] raw file = {raw_csv}")
    print(f"[INFO] raw columns = {len(raw_df.columns)}")

    if "t" not in raw_df.columns:
        raise ValueError(f"{raw_csv.name} 缺少时间列 t")

    if "cluster_smooth" not in cluster_df.columns:
        raise ValueError(f"{cluster_csv.name} 缺少 cluster_smooth 列")

    if "t_start" not in cluster_df.columns or "t_end" not in cluster_df.columns:
        raise ValueError(f"{cluster_csv.name} 缺少 t_start / t_end 列")

    t = make_relative_time_seconds(raw_df["t"])
    signals = build_signals(raw_df)

    if len(signals) == 0:
        print("[DEBUG] first 30 real columns:")
        for i, c in enumerate(raw_df.columns[:30]):
            print(f"{i:02d}: {repr(c)}")

        print("\n[DEBUG] fixed signal valid-point stats:")
        for show_name, col in FIXED_SIGNALS:
            if col in raw_df.columns:
                y = get_numeric_array(raw_df, col)
                n_valid = int(np.isfinite(y).sum())
                print(f"{show_name:20s} | exists=True  | valid_points={n_valid}")
            else:
                print(f"{show_name:20s} | exists=False | valid_points=0")

        raise ValueError(f"{raw_csv.name} 没有找到任何可绘制的固定关键列")

    n_sig = len(signals)
    fig, axes = plt.subplots(
        n_sig + 1,
        1,
        figsize=(FIG_W, FIG_H_PER_SIGNAL * n_sig + FIG_H_CLUSTER_BAR + 1.0),
        sharex=True,
        gridspec_kw={"height_ratios": [1] * n_sig + [0.5]},
    )

    if n_sig == 1:
        axes = [axes[0], axes[1]]

    for ax, (show_name, y_raw, real_col) in zip(axes[:-1], signals):
        y = maybe_interpolate_for_display(y_raw)
        valid = np.isfinite(t) & np.isfinite(y)

        if valid.sum() > 0:
            ax.plot(t[valid], y[valid], linewidth=1.0)

        ax.set_ylabel(show_name, fontsize=9)
        ax.grid(True, linewidth=0.3, alpha=0.7)

        for _, r in cluster_df.iterrows():
            ts = float(r["t_start"])
            te = float(r["t_end"])
            lab = int(r["cluster_smooth"])
            ax.axvspan(ts, te, color=label_to_color(lab), alpha=0.12)

        # 左上角补充真实列名
        ax.text(
            0.01,
            0.92,
            f"{show_name}\n{real_col}",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
            bbox=dict(boxstyle="round,pad=0.2", alpha=0.12),
        )

    ax_bar = axes[-1]
    for _, r in cluster_df.iterrows():
        ts = float(r["t_start"])
        te = float(r["t_end"])
        lab = int(r["cluster_smooth"])
        ax_bar.add_patch(
            plt.Rectangle((ts, 0), max(1e-6, te - ts), 1, color=label_to_color(lab), linewidth=0)
        )
        ax_bar.text((ts + te) / 2, 0.5, str(lab), ha="center", va="center", fontsize=8)

    ax_bar.set_ylim(0, 1)
    ax_bar.set_yticks([])
    ax_bar.set_ylabel("cluster")
    ax_bar.set_xlabel("relative time (s)")
    ax_bar.grid(True, axis="x", linewidth=0.3, alpha=0.7)

    plt.suptitle(f"{split_name} | {flight_name}", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    ensure_dir(out_png.parent)
    plt.savefig(out_png, dpi=220)
    plt.close()


def main():
    ensure_dir(OUT_DIR)

    cluster_files = sorted(CLUSTER_DIR.glob("*.csv"))
    if ONLY_FILES:
        only = set(ONLY_FILES)
        cluster_files = [p for p in cluster_files if p.stem in only]

    for cluster_csv in cluster_files:
        stem = cluster_csv.stem

        # ===== 修改 4：从 split__flight 中解析 flight 名 =====
        split_name, flight_name = parse_cluster_stem(stem)
        raw_csv = RAW_WIDE_DIR / f"{flight_name}.csv"

        try:
            plot_one(cluster_csv, raw_csv, OUT_DIR / f"{stem}__overlay.png")
            print(f"[OK] {stem}")
        except Exception as e:
            print(f"[FAIL] {stem}: {e}")


if __name__ == "__main__":
    main()