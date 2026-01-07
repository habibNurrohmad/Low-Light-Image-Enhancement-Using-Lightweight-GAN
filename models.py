import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------------
# Lightweight building blocks
# -------------------------
class DWSeparableConv(nn.Module):
    """Depthwise separable conv: (depthwise 3x3) + (pointwise 1x1)."""
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, dilation=1, act=True):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=k, stride=s, padding=p, dilation=dilation, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True) if act else nn.Identity()

    def forward(self, x):
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        return self.act(x)

class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

# -------------------------
# MFEM (multi-branch multi-scale module, lightweight)
# Paper version uses 8 branches incl dilated conv and pooling.
# Here we mimic with depthwise separable conv to reduce cost.
# -------------------------
class MFEM(nn.Module):
    def __init__(self, ch):
        super().__init__()
        mid = max(ch // 8, 8)

        # branches (lightweight approximations)
        self.b1 = nn.Sequential(DWSeparableConv(ch, mid, k=3, p=1))
        self.b2 = nn.Sequential(
            nn.Conv2d(ch, mid, kernel_size=(1,3), padding=(0,1), bias=False),
            nn.BatchNorm2d(mid),
            nn.LeakyReLU(0.2, inplace=True),
            DWSeparableConv(mid, mid, k=3, p=2, dilation=2)
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(ch, mid, kernel_size=(3,1), padding=(1,0), bias=False),
            nn.BatchNorm2d(mid),
            nn.LeakyReLU(0.2, inplace=True),
            DWSeparableConv(mid, mid, k=3, p=2, dilation=2)
        )
        self.b4 = nn.Sequential(DWSeparableConv(ch, mid, k=3, p=1), DWSeparableConv(mid, mid, k=3, p=2, dilation=2))
        self.b5 = nn.Sequential(DWSeparableConv(ch, mid, k=3, p=1), DWSeparableConv(mid, mid, k=3, p=3, dilation=3))

        self.b6 = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.LeakyReLU(0.2, inplace=True),
                                nn.MaxPool2d(3, stride=1, padding=1))
        self.b7 = nn.Sequential(nn.Conv2d(ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.LeakyReLU(0.2, inplace=True),
                                nn.AvgPool2d(3, stride=1, padding=1))
        self.b8 = nn.Sequential(DWSeparableConv(ch, mid, k=3, p=5, dilation=5))

        self.fuse = nn.Sequential(
            nn.Conv2d(mid*8, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        feats = torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x), self.b5(x), self.b6(x), self.b7(x), self.b8(x)], dim=1)
        out = self.fuse(feats)
        return out + x  # residual add

# -------------------------
# IAM (illumination attention module: channel + spatial)
# lightweight CBAM-like, adapted
# -------------------------
class ChannelAttn(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        r = max(ch // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, r, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(r, ch, 1, bias=True)
        )

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx = F.adaptive_max_pool2d(x, 1)
        w = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        return x * w

class SpatialAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        w = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * w

class IAM(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.ca = ChannelAttn(ch)
        self.sa = SpatialAttn()

    def forward(self, x):
        x1 = self.ca(x)
        x2 = self.sa(x1)
        return x1 + x2  # preserve features (paper uses add to reduce loss)

# -------------------------
# Down / Up blocks
# -------------------------
class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = DWSeparableConv(in_ch, out_ch, k=3, s=2, p=1)

    def forward(self, x):
        return self.conv(x)

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.deconv(x)))

# -------------------------
# Illumination map branch (non-uniform handling)
# estimates illumination map L in [0,1], used to guide enhancement
# -------------------------
class IlluminationHead(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            DWSeparableConv(ch, ch, k=3, p=1),
            nn.Conv2d(ch, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, feat):
        return self.net(feat)

# -------------------------
# Generator (Encoder-Decoder with MFEM + IAM)
# returns enhanced image + illumination map
# -------------------------
class Generator(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base*2, base*4, base*8, base*8

        self.stem = nn.Sequential(
            ConvBNAct(3, c1, 3, 1, 1),
            ConvBNAct(c1, c1, 3, 1, 1),
            MFEM(c1),
            IAM(c1),
        )

        self.d1 = Down(c1, c2)
        self.b1 = nn.Sequential(ConvBNAct(c2, c2), MFEM(c2))

        self.d2 = Down(c2, c3)
        self.b2 = nn.Sequential(ConvBNAct(c3, c3), MFEM(c3))

        self.d3 = Down(c3, c4)
        self.b3 = nn.Sequential(ConvBNAct(c4, c4), MFEM(c4), IAM(c4))

        self.d4 = Down(c4, c5)
        self.b4 = nn.Sequential(ConvBNAct(c5, c5), ConvBNAct(c5, c5))

        # illumination map estimated from deep features (helps non-uniform)
        self.illum_head = IlluminationHead(c5)

        self.u1 = Up(c5, c4)
        self.f1 = nn.Sequential(DWSeparableConv(c4 + c4, c4), DWSeparableConv(c4, c4))

        self.u2 = Up(c4, c3)
        self.f2 = nn.Sequential(DWSeparableConv(c3 + c3, c3), DWSeparableConv(c3, c3))

        self.u3 = Up(c3, c2)
        self.f3 = nn.Sequential(DWSeparableConv(c2 + c2, c2), DWSeparableConv(c2, c2))

        self.u4 = Up(c2, c1)
        self.f4 = nn.Sequential(DWSeparableConv(c1 + c1, c1), DWSeparableConv(c1, c1))

        self.out = nn.Sequential(
            nn.Conv2d(c1, 3, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        # Encoder
        s1 = self.stem(x)         # c1
        s2 = self.b1(self.d1(s1)) # c2
        s3 = self.b2(self.d2(s2)) # c3
        s4 = self.b3(self.d3(s3)) # c4
        z  = self.b4(self.d4(s4)) # c5

        illum = self.illum_head(z)  # (B,1,H/16,W/16)

        # Decoder with skips
        y = self.u1(z)
        y = self.f1(torch.cat([y, s4], dim=1))

        y = self.u2(y)
        y = self.f2(torch.cat([y, s3], dim=1))

        y = self.u3(y)
        y = self.f3(torch.cat([y, s2], dim=1))

        y = self.u4(y)
        y = self.f4(torch.cat([y, s1], dim=1))

        out = self.out(y)  # [-1,1]
        return out, illum

# -------------------------
# Discriminators (Global + Local) lightweight PatchGAN
# -------------------------
class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch=3, base=32):
        super().__init__()
        c1, c2, c3, c4 = base, base*2, base*4, base*8
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, c1, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            DWSeparableConv(c1, c2, k=3, s=2, p=1),
            DWSeparableConv(c2, c3, k=3, s=2, p=1),
            DWSeparableConv(c3, c4, k=3, s=1, p=1),

            nn.Conv2d(c4, 1, 3, 1, 1)  # patch logits
        )

    def forward(self, x):
        return self.net(x)

class DualDiscriminator(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.global_d = PatchDiscriminator(in_ch=3, base=base)
        self.local_d  = PatchDiscriminator(in_ch=3, base=base)

    def forward_global(self, x):
        return self.global_d(x)

    def forward_local(self, x_crop):
        return self.local_d(x_crop)
