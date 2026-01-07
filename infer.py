import os
import argparse
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as T
from PIL import Image

from models import Generator
from utils import denorm_tanh

class TestFolder(torch.utils.data.Dataset):
    def __init__(self, test_dir, img_size=256):
        self.paths = sorted([os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.lower().endswith(".jpg")])
        self.tf = T.Compose([T.Resize((img_size, img_size), antialias=True), T.ToTensor()])

    def __len__(self): return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        x = Image.open(p).convert("RGB")
        return self.tf(x), os.path.basename(p)

def save_img(t, out_path):
    # t: [0,1] CxHxW
    arr = (t.clamp(0,1).permute(1,2,0).cpu().numpy() * 255).astype("uint8")
    Image.fromarray(arr).save(out_path)

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test_dir", required=True)
    ap.add_argument("--out_dir", default="runs/infer")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    G = Generator(base=args.base).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    G.load_state_dict(ckpt["G"], strict=True)
    G.eval()

    ds = TestFolder(args.test_dir, args.img_size)
    dl = DataLoader(ds, batch_size=1, shuffle=False)

    for x, name in tqdm(dl):
        x = x.to(device)          # [0,1]
        x_t = x * 2 - 1           # [-1,1]
        y_t, illum = G(x_t)
        y = denorm_tanh(y_t)
        save_img(y[0], os.path.join(args.out_dir, name[0]))

if __name__ == "__main__":
    main()
