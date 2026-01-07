import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

class GANLoss(nn.Module):
    """LSGAN for stability (common for image-to-image GAN)."""
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, pred, is_real: bool):
        target = torch.ones_like(pred) if is_real else torch.zeros_like(pred)
        return self.mse(pred, target)

class VGGPerceptual(nn.Module):
    def __init__(self, layer_ids=(3, 8, 15, 22)):
        super().__init__()
        vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.DEFAULT).features
        self.slices = nn.ModuleList()
        prev = 0
        for lid in layer_ids:
            self.slices.append(nn.Sequential(*[vgg[i] for i in range(prev, lid)]))
            prev = lid
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x, y):
        # x,y in [0,1]
        loss = 0.0
        for s in self.slices:
            x = s(x)
            y = s(y)
            loss = loss + F.l1_loss(x, y)
        return loss

def color_loss_rgb_mean(x, y):
    """
    Mimic paper's channel-wise color loss idea (difference of channel sums/means).
    x,y: [0,1]
    """
    # mean per channel
    mx = x.mean(dim=[2,3])
    my = y.mean(dim=[2,3])
    return F.l1_loss(mx, my)

def total_variation(x):
    return (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean() + (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()

def exposure_control_loss(img, patch=16, target=0.6):
    """
    Exposure control to handle non-uniform illumination:
    encourage local mean brightness close to target.
    img: [0,1], Bx3xHxW
    """
    gray = img.mean(dim=1, keepdim=True)
    # average pooling over patches
    mean = F.avg_pool2d(gray, kernel_size=patch, stride=patch)
    tgt = torch.full_like(mean, target)
    return F.mse_loss(mean, tgt)

def illumination_consistency_loss(illum_pred, low_img):
    """
    Make illumination map correlate with low image brightness (non-uniform guidance).
    illum_pred: Bx1xhxw in [0,1]
    low_img: Bx3xHxW in [0,1]
    """
    low_gray = low_img.mean(dim=1, keepdim=True)
    low_small = F.interpolate(low_gray, size=illum_pred.shape[-2:], mode="bilinear", align_corners=False)
    return F.l1_loss(illum_pred, low_small)
