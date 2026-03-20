from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    # ===== 数据路径 =====
    patch_index_csv: Path = Path(r"processed/wide_flights_patches/patch_index_no_failure.csv")

    # ===== Patch / 事件流设置 =====
    # tokenizer 每个窗口最多取多少事件
    max_events_per_patch: int = 256

    # ===== 模型维度 =====
    d_model: int = 192
    n_heads: int = 6
    dropout: float = 0.05

    # 时间编码（Δt）MLP 隐层
    time_mlp_hidden: int = 128

    # value 投影维度（把 scalar value -> d_model）
    value_mlp_hidden: int = 128

    # ===== BERT Encoder =====
    num_layers: int = 6
    ff_dim: int = 512

    # 序列训练：每个 batch 采样的窗口 token 序列长度
    seq_len: int = 64

    # ===== backbone 训练 =====
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_epochs: int = 100
    mask_ratio: float = 0.50
    grad_clip: float = 1.0
    seed: int = 42

    # ===== 标准化 =====
    # 如果你上游已经做过严格一致的标准化，可以改成 False
    use_sensor_value_normalization: bool = True
    sensor_norm_eps: float = 1e-6

    # ===== 聚类 / 推理 =====
    # 为了保证所有 flight 的类别一致，这里默认使用全局 KMeans
    global_num_clusters: int = 4
    cluster_n_init: int = 20
    cluster_smooth_k: int = 7
    min_run_length: int = 3

    # ===== multi-expert 重构训练 =====
    val_ratio: float = 0.1
    min_samples_per_cluster: int = 50
    reconstruct_hidden_dim: int = 256
    reconstruct_target: str = "h_plus_missing"
    use_huber_loss: bool = False
    freeze_backbone: bool = True
    early_stop_patience: int = 8
    early_stop_min_delta: float = 1e-4

    # ===== 缺失/稀疏模式建模 =====
    use_missing_features: bool = True
    missing_loss_weight: float = 0.35
    h_loss_weight: float = 1.0

    # ===== 推理融合分数 =====
    score_weight_h: float = 1.0
    score_weight_meta: float = 0.70
    score_weight_jump: float = 0.45
    score_ema_alpha: float = 0.35

    # ===== 输出 =====
    out_dir: Path = Path(r".\runs\phase_discovery")
