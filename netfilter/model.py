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


class NetRemoverV5(nn.Module):
    """Light full-resolution stem/head with the heavy work at 1/2 resolution and below.
    The 1/2-res decoder feeds a pixel-shuffle residual, refined by a tiny full-res conv pair."""
    def __init__(self, in_frames=1, ch=(32, 64, 96, 128, 160), stem=12):
        super().__init__()
        self.in_frames = in_frames; self.mult = 2 ** len(ch)
        self.stem = nn.Sequential(nn.Conv2d(3 * in_frames, stem, 3, padding=1), nn.LeakyReLU(0.1, True))
        self.enc = nn.ModuleList([cb(stem if i == 0 else ch[i - 1], ch[i]) for i in range(len(ch))])
        self.dec = nn.ModuleList([cb(ch[i + 1] + ch[i], ch[i]) for i in range(len(ch) - 1)])
        self.head = nn.Conv2d(ch[0], 12, 3, padding=1)
        self.refine = nn.Sequential(nn.Conv2d(6, 8, 3, padding=1), nn.LeakyReLU(0.1, True), nn.Conv2d(8, 3, 3, padding=1))
    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.mult, (-W) % self.mult
        cur = x[:, :3]
        if ph or pw: x = F.pad(x, (0, pw, 0, ph), mode='replicate')
        s = self.stem(x)
        feats = []; t = s
        for i, e in enumerate(self.enc):
            t = e(F.avg_pool2d(t, 2)); feats.append(t)
        for i in reversed(range(len(self.dec))):
            t = self.dec[i](torch.cat([F.interpolate(t, size=feats[i].shape[-2:], mode='bilinear', align_corners=False), feats[i]], 1))
        r1 = F.pixel_shuffle(self.head(t), 2)
        x3 = x[:, :3]
        r = r1 + self.refine(torch.cat([x3, r1], 1))
        return cur + r[:, :, :H, :W]
