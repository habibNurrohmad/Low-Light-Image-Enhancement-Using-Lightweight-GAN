from dataclasses import dataclass

@dataclass
class TrainConfig:
    # Data
    data_root: str
    img_size: int = 256
    num_workers: int = 4

    # Training
    batch_size: int = 8
    epochs: int = 50
    lr_g: float = 2e-4
    lr_d: float = 2e-4
    betas: tuple = (0.5, 0.999)
    device: str = "cuda"

    # Lightweight
    base_channels: int = 32   # 64 untuk lebih “berat”, 32 lebih ringan
    use_amp: bool = True

    # Local discriminator crop
    local_crop: int = 128

    # Loss weights
    lambda_l1: float = 10.0
    lambda_perc: float = 1.0
    lambda_color: float = 2.0
    lambda_illum: float = 1.0
    lambda_exposure: float = 1.0
    lambda_tv_illum: float = 0.2

    # Logging / checkpoints
    save_every: int = 1
    out_dir: str = "runs/loli_gan_light"
