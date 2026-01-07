import os
from tqdm import tqdm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import TrainConfig
from data import LoLIStreetPaired
from models import Generator, DualDiscriminator
from losses import (
    GANLoss, VGGPerceptual, color_loss_rgb_mean,
    exposure_control_loss, illumination_consistency_loss, total_variation
)
from utils import random_crop, denorm_tanh, save_grid

def train(cfg: TrainConfig):
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.out_dir, exist_ok=True)

    ds_tr = LoLIStreetPaired(cfg.data_root, "Train", cfg.img_size)
    ds_va = LoLIStreetPaired(cfg.data_root, "Val", cfg.img_size)
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    G = Generator(base=cfg.base_channels).to(device)
    D = DualDiscriminator(base=cfg.base_channels).to(device)

    opt_g = torch.optim.Adam(G.parameters(), lr=cfg.lr_g, betas=cfg.betas)
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg.lr_d, betas=cfg.betas)

    gan_loss = GANLoss().to(device)
    vgg = VGGPerceptual().to(device)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)

    def to01(x_tanh):
        return denorm_tanh(x_tanh).clamp(0, 1)

    for epoch in range(1, cfg.epochs + 1):
        G.train(); D.train()
        pbar = tqdm(dl_tr, desc=f"Epoch {epoch}/{cfg.epochs}")
        for batch in pbar:
            low = batch["low"].to(device)   # [0,1]
            high = batch["high"].to(device) # [0,1]

            # map to [-1,1] for generator I/O consistency
            low_t = low * 2 - 1
            high_t = high * 2 - 1

            # ---------------------
            # 1) Train Discriminators
            # ---------------------
            with torch.cuda.amp.autocast(enabled=cfg.use_amp):
                fake_t, illum = G(low_t)
                fake = to01(fake_t)

                # global D
                d_real_g = D.forward_global(high)
                d_fake_g = D.forward_global(fake.detach())

                # local D (random crop)
                high_crop = random_crop(high, cfg.local_crop)
                fake_crop = random_crop(fake.detach(), cfg.local_crop)
                d_real_l = D.forward_local(high_crop)
                d_fake_l = D.forward_local(fake_crop)

                loss_d = (
                    gan_loss(d_real_g, True) + gan_loss(d_fake_g, False) +
                    gan_loss(d_real_l, True) + gan_loss(d_fake_l, False)
                ) * 0.5

            opt_d.zero_grad(set_to_none=True)
            scaler.scale(loss_d).backward()
            scaler.step(opt_d)

            # ---------------------
            # 2) Train Generator
            # ---------------------
            with torch.cuda.amp.autocast(enabled=cfg.use_amp):
                fake_t, illum = G(low_t)
                fake = to01(fake_t)

                # adversarial (want fool D)
                g_adv = gan_loss(D.forward_global(fake), True) + gan_loss(D.forward_local(random_crop(fake, cfg.local_crop)), True)

                # reconstruction
                g_l1 = F.l1_loss(fake_t, high_t)

                # perceptual + color
                g_perc = vgg(fake, high)
                g_col  = color_loss_rgb_mean(fake, high)

                # non-uniform illumination handling
                g_illum = illumination_consistency_loss(illum, low) + cfg.lambda_tv_illum * total_variation(illum)
                g_exp   = exposure_control_loss(fake, patch=16, target=0.6)

                loss_g = (
                    g_adv +
                    cfg.lambda_l1 * g_l1 +
                    cfg.lambda_perc * g_perc +
                    cfg.lambda_color * g_col +
                    cfg.lambda_illum * g_illum +
                    cfg.lambda_exposure * g_exp
                )

            opt_g.zero_grad(set_to_none=True)
            scaler.scale(loss_g).backward()
            scaler.step(opt_g)
            scaler.update()

            pbar.set_postfix({
                "D": float(loss_d.detach().cpu()),
                "G": float(loss_g.detach().cpu()),
                "adv": float(g_adv.detach().cpu()),
                "l1": float(g_l1.detach().cpu()),
                "exp": float(g_exp.detach().cpu()),
            })

        # ---------------------
        # Validation snapshot
        # ---------------------
        G.eval()
        with torch.no_grad():
            batch = next(iter(dl_va))
            low = batch["low"].to(device)
            high = batch["high"].to(device)
            low_t = low * 2 - 1
            fake_t, illum = G(low_t)
            fake = to01(fake_t)
            grid = torch.cat([low, fake, high], dim=0)  # show low | fake | high
            save_grid(grid, os.path.join(cfg.out_dir, f"val_epoch_{epoch:03d}.png"), nrow=cfg.batch_size)

        # checkpoint
        if epoch % cfg.save_every == 0:
            ckpt = {
                "G": G.state_dict(),
                "D": D.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "epoch": epoch,
                "cfg": cfg.__dict__,
            }
            torch.save(ckpt, os.path.join(cfg.out_dir, f"ckpt_{epoch:03d}.pt"))

if __name__ == "__main__":
    # Anda isi data_root dari path kagglehub
    # contoh: cfg = TrainConfig(data_root="/path/1/LoLI-Street Dataset")
    raise SystemExit("Jalankan dari run_train.py agar data_root otomatis dari kagglehub.")
