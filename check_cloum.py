# -*- coding: utf-8 -*-
from pathlib import Path
import pandas as pd

RAW_WIDE_DIR = Path(r"F:\UAV_2\processed\wide_flights")
FILE_NAME = "carbonZ_2018-07-18-15-53-31_1_engine_failure.csv"

raw_csv = RAW_WIDE_DIR / FILE_NAME
print("[INFO] file path =", raw_csv)
print("[INFO] exists    =", raw_csv.exists())

# 尝试普通读取
df = pd.read_csv(raw_csv, nrows=3)
df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

print("[INFO] total columns =", len(df.columns))
print("[INFO] first 30 columns:")
for i, c in enumerate(df.columns[:30]):
    print(f"{i:02d}: {repr(c)}")

target_cols = [
    "t",
    "failure_status-engines:field.data",
    "mavctrl-rpy:field.x",
    "mavctrl-rpy:field.y",
    "mavctrl-rpy:field.z",
    "mavros-battery:field.voltage",
    "mavros-battery:field.current",
    "mavros-global_position-compass_hdg:field.data",
    "mavros-global_position-global:field.altitude",
    "mavros-global_position-rel_alt:field.data",
    "mavros-local_position-velocity:field.twist.linear.x",
    "mavros-local_position-velocity:field.twist.linear.y",
    "mavros-local_position-velocity:field.twist.linear.z",
    "mavros-vfr_hud:field.groundspeed",
    "mavros-vfr_hud:field.throttle",
    "mavros-vfr_hud:field.altitude",
    "mavros-vfr_hud:field.climb",
]

print("\n[INFO] target column existence:")
for c in target_cols:
    print(f"{c}: {c in df.columns}")