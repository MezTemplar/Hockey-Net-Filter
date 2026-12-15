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


def _sep_max(x, k):
    return F.max_pool2d(F.max_pool2d(x, (1, k), 1, (0, k // 2)), (k, 1), 1, (k // 2, 0))

def _sep_avg(x, k):
    return F.avg_pool2d(F.avg_pool2d(x, (1, k), 1, (0, k // 2), count_include_pad=False), (k, 1), 1, (k // 2, 0), count_include_pad=False)


class Calibrated(nn.Module):
    """Wraps a net-removal model with a darken-only low-frequency correction.
    Reference brightness comes from pixels away from any thin dark line in the *input* (the net does not change them);
    where the model's output is locally brighter than that reference, it is pulled back. Gated to regions the model changed.
    Line detection runs at full resolution; the smooth correction is computed at half resolution."""
    def __init__(self, base, thr=10 / 255., win=11, gate_win=15, gate_k=40.0, strength=1.5, smooth=7, dark=0.12):
        super().__init__()
        self.base, self.thr, self.win, self.gate_win, self.gate_k, self.strength, self.smooth, self.dark = base, thr, win, gate_win, gate_k, strength, smooth, dark
    def forward(self, x):
        out = self.base(x)
        y = x.mean(1, keepdim=True)
        clo = -_sep_max(-_sep_max(y, 5), 5)
        G = 1 - _sep_max(((clo - y) > self.thr).to(x.dtype), 5)
        d = (out - x).abs().mean(1, keepdim=True)
        h = lambda t: F.avg_pool2d(t, 2)
        y2 = _sep_avg(h(y), 5); clo2 = -_sep_max(-_sep_max(y2, 17), 17)
        keep = 1 - _sep_max(((clo2 - y2) > self.dark).to(x.dtype), 5)   # exclude thick dark structures (rope, players) from the reference
        G2, xG2, out2, d2 = h(G) * keep, h(x * G) * keep, h(out), h(d)
        den = _sep_avg(G2, self.win); ref = _sep_avg(xG2, self.win) / den.clamp(min=1e-3); lf = _sep_avg(out2, self.win)
        gate = (_sep_avg(d2, self.gate_win) * self.gate_k).clamp(0, 1)
        delta = (ref - lf).clamp(max=0) * ((den - 0.05) / 0.15).clamp(0, 1) * gate
        delta = _sep_avg(delta, self.smooth)
        delta = F.interpolate(delta, scale_factor=2, mode='bilinear', align_corners=False)
        return (out + self.strength * delta).clamp(0, 1)
