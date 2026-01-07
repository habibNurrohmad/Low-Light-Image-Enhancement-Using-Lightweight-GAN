import os
import torch
import torchvision.utils as vutils

def random_crop(img, crop_size):
    # img: BxCxHxW
    b, c, h, w = img.shape
    if h == crop_size and w == crop_size:
        return img
    top = torch.randint(0, h - crop_size + 1, (1,)).item()
    left = torch.randint(0, w - crop_size + 1, (1,)).item()
    return img[:, :, top:top+crop_size, left:left+crop_size]

def denorm_tanh(x):
    # x in [-1,1] -> [0,1]
    return (x + 1.0) * 0.5

def save_grid(tensors, path, nrow=4):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vutils.save_image(tensors, path, nrow=nrow)
