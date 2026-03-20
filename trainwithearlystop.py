from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import pandas as pd

from config import Config
from utils.seed import set_seed
from utils.io import ensure_dir, save_json

from data.patch_dataset import PatchSequenceDataset
from data.collate import collate_patch_sequences
from models.model import PhaseDiscoveryModel


def infer_num_sensors_from_index(patch_index_csv: Path) -> int:
    """
    从任意一个 npz 里推断 D（传感器维度数）= X.shape[1]
    """
    df = pd.read_csv(patch_index_csv)
    p = str(df.iloc[0]["npz_path"])
    data = np.load(p)
    return int(data["X"].shape[1])


def compute_sensor_stats_from_patch_index(
    patch_index_csv: Path,
    num_sensors: int,
    eps: float = 1e-6,
):
    """
    统计所有 patch 中、所有有效事件位置的按传感器均值/std。

    约定：
    - npz["X"]    : shape = (L, D)
    - npz["mask"] : shape = (L, D), 1 表示该时刻该传感器有有效观测

    返回：
    - mean: (D,)
    - std : (D,)
    """
    df = pd.read_csv(patch_index_csv)

    count = np.zeros(num_sensors, dtype=np.float64)
    sum_ = np.zeros(num_sensors, dtype=np.float64)
    sq_sum = np.zeros(num_sensors, dtype=np.float64)

    for _, r in tqdm(df.iterrows(), total=len(df), desc="compute sensor stats"):
        data = np.load(str(r["npz_path"]))
        X = data["X"].astype(np.float64)   # (L,D)
        M = data["mask"].astype(np.uint8)  # (L,D)

        idx_l, idx_d = np.where(M == 1)
        if idx_l.size == 0:
            continue

        vals = X[idx_l, idx_d]
        np.add.at(count, idx_d, 1.0)
        np.add.at(sum_, idx_d, vals)
        np.add.at(sq_sum, idx_d, vals * vals)

    mean = np.zeros(num_sensors, dtype=np.float32)
    std = np.ones(num_sensors, dtype=np.float32)

    valid = count > 0
    mean[valid] = (sum_[valid] / count[valid]).astype(np.float32)

    var = np.zeros(num_sensors, dtype=np.float64)
    var[valid] = sq_sum[valid] / count[valid] - (sum_[valid] / count[valid]) ** 2
    var = np.maximum(var, 0.0)

    std[valid] = np.sqrt(var[valid]).astype(np.float32)
    std = np.maximum(std, eps).astype(np.float32)

    return mean, std


def check_batch_for_debug(batch, model, enable_tokenizer_debug=True, print_stat=False):
    """
    复用你原来的 debug 检查逻辑
    """
    dt = batch["dt"]
    value = batch["value"]
    event_mask = batch["event_mask"]  # bool
    win_mask = batch["win_mask"]      # bool

    # 1) 每个窗口事件数
    events_per_win = event_mask.sum(dim=-1)  # (B,S)
    empty_win = (events_per_win == 0) & win_mask
    if empty_win.any():
        idx = empty_win.nonzero(as_tuple=False)[0].tolist()
        print("[BAD] found empty window (no events) at batch idx:", idx,
              "empty_count=", int(empty_win.sum().item()))
        raise RuntimeError("Empty window exists: patch->events is empty.")

    # 2) dt/value 非有限检查
    if not torch.isfinite(dt).all():
        bad = (~torch.isfinite(dt)).nonzero(as_tuple=False)[0].tolist()
        print("[BAD] dt contains NaN/Inf at:", bad)
        raise RuntimeError("dt has NaN/Inf")

    if not torch.isfinite(value).all():
        bad = (~torch.isfinite(value)).nonzero(as_tuple=False)[0].tolist()
        print("[BAD] value contains NaN/Inf at:", bad)
        raise RuntimeError("value has NaN/Inf")

    # 3) tokenizer 输出检查
    if enable_tokenizer_debug:
        device = next(model.parameters()).device
        dt_d = batch["dt"].to(device)
        sensor_d = batch["sensor"].to(device)
        value_d = batch["value"].to(device)
        event_mask_d = batch["event_mask"].to(device)

        with torch.no_grad():
            h_dbg = model.tokenizer(dt_d, sensor_d, value_d, event_mask_d)  # (B,S,D)

        bad_h = ~torch.isfinite(h_dbg)
        if bad_h.any():
            b, s, d = bad_h.nonzero(as_tuple=False)[0].tolist()
            print(f"[BAD] tokenizer h has NaN/Inf at (b={b}, s={s}, d={d})")
            em = event_mask_d[b, s]
            n_evt = int(em.sum().item())
            v = value_d[b, s][em]
            tdt = dt_d[b, s][em]
            print("[STAT] offending window events:", n_evt,
                  "dt max:", float(tdt.max()) if n_evt else None,
                  "value abs max:", float(v.abs().max()) if n_evt else None)
            raise RuntimeError("Tokenizer output non-finite.")

    if print_stat:
        win_mask_cpu = win_mask.detach().cpu()
        ew = events_per_win[win_mask_cpu]
        if ew.numel() > 0:
            print("[STAT] dt max:", float(batch["dt"].max()),
                  "value abs max:", float(batch["value"].abs().max()),
                  "events_per_win min/median/max:",
                  int(ew.min()), int(ew.median()), int(ew.max()))


@torch.no_grad()
def evaluate(model, dl, cfg, debug=False):
    """
    在验证集上计算平均 loss
    """
    model.eval()
    losses = []

    for batch in tqdm(dl, desc="valid", leave=False):
        check_batch_for_debug(
            batch,
            model,
            enable_tokenizer_debug=debug,
            print_stat=False,
        )

        loss, z, h_tgt, _ = model(batch, mask_ratio=cfg.mask_ratio)

        if not torch.isfinite(loss):
            print("[BAD] val loss is non-finite")
            raise RuntimeError("Non-finite val loss detected.")

        if not torch.isfinite(z).all():
            bad = (~torch.isfinite(z)).nonzero(as_tuple=False)[0].tolist()
            print("[BAD] val z contains NaN/Inf at:", bad)
            raise RuntimeError("Non-finite val z detected.")

        if not torch.isfinite(h_tgt).all():
            bad = (~torch.isfinite(h_tgt)).nonzero(as_tuple=False)[0].tolist()
            print("[BAD] val h_target contains NaN/Inf at:", bad)
            raise RuntimeError("Non-finite val h_target detected.")

        losses.append(float(loss.item()))

    model.train()
    return sum(losses) / max(1, len(losses))


def main():
    cfg = Config()
    ensure_dir(cfg.out_dir)
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ===== 早停相关参数：如果 Config 里没有，就用这里的默认值 =====
    val_ratio = getattr(cfg, "val_ratio", 0.1)
    early_stop_patience = getattr(cfg, "early_stop_patience", 10)
    early_stop_min_delta = getattr(cfg, "early_stop_min_delta", 1e-4)
    debug_tokenizer_every_epoch = getattr(cfg, "debug_tokenizer_every_epoch", False)

    # ===== 标准化相关参数：如果 Config 里没有，就用这里的默认值 =====
    use_sensor_value_normalization = getattr(cfg, "use_sensor_value_normalization", True)
    sensor_norm_eps = getattr(cfg, "sensor_norm_eps", 1e-6)

    num_sensors = infer_num_sensors_from_index(cfg.patch_index_csv)

    # ===== 统计每个传感器的 value 均值/标准差，用于标准化 =====
    sensor_mean = None
    sensor_std = None
    if use_sensor_value_normalization:
        sensor_mean, sensor_std = compute_sensor_stats_from_patch_index(
            cfg.patch_index_csv,
            num_sensors=num_sensors,
            eps=sensor_norm_eps,
        )
        np.savez(
            cfg.out_dir / "sensor_stats.npz",
            mean=sensor_mean,
            std=sensor_std,
        )
        print("[INFO] sensor normalization stats saved to:", cfg.out_dir / "sensor_stats.npz")

    ds = PatchSequenceDataset(
        patch_index_csv=cfg.patch_index_csv,
        seq_len=cfg.seq_len,
        max_events_per_patch=cfg.max_events_per_patch,
    )

    # ===== 划分训练/验证集 =====
    n_total = len(ds)
    n_val = max(1, int(n_total * val_ratio))
    n_train = n_total - n_val
    if n_train <= 0:
        raise ValueError(f"Dataset too small for val split: total={n_total}, val={n_val}")

    train_ds, val_ds = random_split(
        ds,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    train_dl = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_patch_sequences,
        pin_memory=torch.cuda.is_available(),
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_patch_sequences,
        pin_memory=torch.cuda.is_available(),
    )

    model = PhaseDiscoveryModel(
        num_sensors=num_sensors,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        ff_dim=cfg.ff_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
        time_hidden=cfg.time_mlp_hidden,
        value_hidden=cfg.value_mlp_hidden,
        use_value_normalization=use_sensor_value_normalization,
        norm_eps=sensor_norm_eps,
    ).to(device)

    # ===== 把统计好的标准化参数写入 tokenizer =====
    if use_sensor_value_normalization and sensor_mean is not None and sensor_std is not None:
        model.set_normalization_stats(
            torch.from_numpy(sensor_mean),
            torch.from_numpy(sensor_std),
        )
        print("[INFO] sensor normalization stats loaded into model.")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    save_json(cfg.__dict__, cfg.out_dir / "config.json")

    # ===== 早停状态 =====
    best_val_loss = float("inf")
    best_epoch = -1
    patience_counter = 0

    model.train()
    for epoch in range(cfg.num_epochs):
        pbar = tqdm(train_dl, desc=f"epoch {epoch + 1}/{cfg.num_epochs}")
        losses = []

        for batch_idx, batch in enumerate(pbar):
            opt.zero_grad(set_to_none=True)

            # ====== DEBUG：检查输入 batch 是否有 NaN/Inf/空窗口 ======
            check_batch_for_debug(
                batch,
                model,
                enable_tokenizer_debug=debug_tokenizer_every_epoch,
                print_stat=(batch_idx == 0),  # 每个 epoch 只打印一次统计，避免刷屏
            )

            loss, z, h_tgt, win_mask = model(batch, mask_ratio=cfg.mask_ratio)

            # ====== DEBUG2：定位 NaN 出现在 h/z/pred/loss 的哪一步 ======
            if not torch.isfinite(loss):
                print("[BAD] loss is non-finite")

            if not torch.isfinite(z).all():
                bad = (~torch.isfinite(z)).nonzero(as_tuple=False)[0].tolist()
                print("[BAD] z contains NaN/Inf at:", bad)

            if not torch.isfinite(h_tgt).all():
                bad = (~torch.isfinite(h_tgt)).nonzero(as_tuple=False)[0].tolist()
                print("[BAD] h_target contains NaN/Inf at:", bad)
            # ====== DEBUG2 end ======

            if (not torch.isfinite(loss)) or (not torch.isfinite(z).all()) or (not torch.isfinite(h_tgt).all()):
                raise RuntimeError("Non-finite detected after forward()")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            losses.append(float(loss.item()))
            train_loss_so_far = sum(losses) / max(1, len(losses))
            pbar.set_postfix(train_loss=train_loss_so_far)

        train_loss = sum(losses) / max(1, len(losses))
        val_loss = evaluate(
            model,
            val_dl,
            cfg,
            debug=False,  # 验证阶段默认关掉 tokenizer 额外 debug，避免太慢
        )

        print(
            f"[INFO] epoch={epoch + 1} "
            f"train_loss={train_loss:.6f} "
            f"val_loss={val_loss:.6f} "
            f"best_val_loss={best_val_loss:.6f}"
        )

        # ===== 保存最后一个 checkpoint =====
        last_ckpt = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "num_sensors": num_sensors,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "sensor_mean": sensor_mean,
            "sensor_std": sensor_std,
        }
        torch.save(last_ckpt, cfg.out_dir / "last.pt")
        torch.save(last_ckpt, cfg.out_dir / f"ckpt_epoch{epoch + 1}.pt")

        # ===== 早停逻辑：基于 val loss =====
        if val_loss < best_val_loss - early_stop_min_delta:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            patience_counter = 0

            best_ckpt = {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "num_sensors": num_sensors,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "sensor_mean": sensor_mean,
                "sensor_std": sensor_std,
            }
            torch.save(best_ckpt, cfg.out_dir / "best.pt")
            print(f"[INFO] best model updated at epoch {epoch + 1}")
        else:
            patience_counter += 1
            print(f"[INFO] early-stop counter: {patience_counter}/{early_stop_patience}")

            if patience_counter >= early_stop_patience:
                print(
                    f"[EARLY STOP] stop at epoch {epoch + 1}, "
                    f"best epoch = {best_epoch}, best val loss = {best_val_loss:.6f}"
                )
                break

    print("[OK] training done. ckpts saved to:", cfg.out_dir)
    if best_epoch > 0:
        print(f"[OK] best checkpoint: {cfg.out_dir / 'best.pt'} (epoch={best_epoch})")


if __name__ == "__main__":
    main()