import os
import kagglehub
from config import TrainConfig
from train import train

if __name__ == "__main__":
    path = kagglehub.dataset_download("tanvirnwu/loli-street-low-light-image-enhancement-of-street")
    print("Dataset downloaded at:", path)

    # sesuai struktur yang Anda tulis:
    # path/1/LoLI-Street Dataset/Train/low ...
    data_root = os.path.join(path, "1", "LoLI-Street Dataset")

    cfg = TrainConfig(
        data_root=data_root,
        img_size=256,
        batch_size=8,
        epochs=50,
        base_channels=32,  # lightweight
        out_dir="runs/loli_gan_light"
    )
    train(cfg)
