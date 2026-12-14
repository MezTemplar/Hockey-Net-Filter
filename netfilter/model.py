import torch, torch.nn as nn, torch.nn.functional as F

def cb(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.LeakyReLU(0.1, True), nn.Conv2d(o, o, 3, padding=1), nn.LeakyReLU(0.1, True))

class NetRemover(nn.Module):
    """Fully-convolutional residual U-Net with len(ch)-1 downsamplings; in_frames>1 stacks frames on channels."""
    def __init__(self, in_frames=1, ch=(16, 32, 64, 96, 128, 160)):
        super().__init__()
        self.in_frames = in_frames; self.mult = 2 ** (len(ch) - 1)
        self.enc = nn.ModuleList([cb(3 * in_frames if i == 0 else ch[i - 1], ch[i]) for i in range(len(ch))])
        self.dec = nn.ModuleList([cb(ch[i + 1] + ch[i], ch[i]) for i in range(len(ch) - 1)])
        self.out = nn.Conv2d(ch[0], 3, 3, padding=1)
    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.mult, (-W) % self.mult
        cur = x[:, :3]
        if ph or pw: x = F.pad(x, (0, pw, 0, ph), mode='replicate')
        feats = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.avg_pool2d(x, 2)); feats.append(x)
        x = feats[-1]
        for i in reversed(range(len(self.dec))):
            x = self.dec[i](torch.cat([F.interpolate(x, size=feats[i].shape[-2:], mode='bilinear', align_corners=False), feats[i]], 1))
        r = self.out(x)
        return cur + r[:, :, :H, :W]
