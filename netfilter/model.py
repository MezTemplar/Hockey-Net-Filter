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
    def __init__(self, base, thr=10 / 255., win=11, gate_win=15, gate_k=40.0, strength=1.5, smooth=7, dark=0.12, two_sided=False, gf_r=12, gf_eps=0.0, gf_lo=0.03, gf_hi=0.07, no_darken=None, lf_eps=0.02, lf_r=5, lf_scale=8):
        super().__init__()
        self.base, self.thr, self.win, self.gate_win, self.gate_k, self.strength, self.smooth, self.dark, self.two_sided = base, thr, win, gate_win, gate_k, strength, smooth, dark, two_sided
        self.gf_r, self.gf_eps, self.gf_lo, self.gf_hi, self.no_darken = gf_r, gf_eps, gf_lo, gf_hi, no_darken
        self.lf_eps, self.lf_r, self.lf_scale = lf_eps, lf_r, lf_scale
    def forward(self, x):
        out = self.base(x)
        if self.no_darken is not None: out = torch.maximum(out, x - self.no_darken)   # a dark net only ever darkens: removing it never makes a pixel darker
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
        delta = (ref - lf) if self.two_sided else (ref - lf).clamp(max=0)
        delta = delta * ((den - 0.05) / 0.15).clamp(0, 1) * gate
        delta = _sep_avg(delta, self.smooth)
        delta = F.interpolate(delta, scale_factor=2, mode='bilinear', align_corners=False)
        out = (out + self.strength * delta).clamp(0, 1)
        if self.lf_eps > 0:
            # Cloudy repaint lives at scales of 20 px and up. Smooth only that coarse layer (edge-preserving), so thin faint lines such as faceoff circles stay in the detail layer.
            S = self.lf_scale; I = F.avg_pool2d(out, S); k = 2 * self.lf_r + 1
            mean = _sep_avg(I, k); var = _sep_avg(I * I, k) - mean * mean
            a = var / (var + self.lf_eps); sm = _sep_avg(a, k) * I + _sep_avg(mean - a * mean, k)
            ch = _sep_avg(F.avg_pool2d((out - x).abs().mean(1, keepdim=True), S), 5)
            g = ((ch - self.gf_lo) / (self.gf_hi - self.gf_lo)).clamp(0, 1)
            out = (out + F.interpolate((sm - I) * g, scale_factor=S, mode='bilinear', align_corners=False)).clamp(0, 1)
        if self.gf_eps <= 0: return out
        # Where the network rewrote a lot of the picture (dense net) its repaint can be cloudy. A self-guided filter flattens low-contrast
        # variation there and keeps strong edges (rope, players, sticks, ice lines).
        I = F.avg_pool2d(out, 2); k = 2 * self.gf_r + 1
        mean = _sep_avg(I, k); var = _sep_avg(I * I, k) - mean * mean
        a = var / (var + self.gf_eps); smooth_ = _sep_avg(a, k) * I + _sep_avg(mean - a * mean, k)
        ch = _sep_avg(F.avg_pool2d((out - x).abs().mean(1, keepdim=True), 2), 31)
        g = ((ch - self.gf_lo) / (self.gf_hi - self.gf_lo)).clamp(0, 1)
        return (out + F.interpolate((smooth_ - I) * g, scale_factor=2, mode='bilinear', align_corners=False)).clamp(0, 1)


def _vmax(x, k): return F.max_pool2d(x, (k, 1), 1, (k // 2, 0))
def _hmax(x, k): return F.max_pool2d(x, (1, k), 1, (0, k // 2))


class StrandFilter(nn.Module):
    """Removes the thin, long, nearly horizontal strands the network leaves behind, mostly in motion-blurred pans where
    the vertical net lines smear away and only the horizontal ones stay sharp. A strand is a dark line thinner than `k` rows
    and at least `run` px long; it is filled from the rows above and below. It acts only where several strands sit
    together (a net, not a stick) and where the network has already changed the picture (not on ceiling trusses)."""
    def __init__(self, base, k=9, thr=0.04, run=15, dens_win=41, dens_lo=0.015, dens_hi=0.045, gate_win=31, gate_k=40.0):
        super().__init__()
        self.base, self.k, self.thr, self.run, self.dens_win, self.dens_lo, self.dens_hi, self.gate_win, self.gate_k = base, k, thr, run, dens_win, dens_lo, dens_hi, gate_win, gate_k
    def forward(self, x):
        out = self.base(x)
        y = out.mean(1, keepdim=True)
        clo = -_vmax(-_vmax(y, self.k), self.k)                       # vertical closing
        cand = ((clo - y) > self.thr).to(x.dtype)
        r = self.run
        lh = _hmax(-_hmax(-cand, r), r)                                # horizontal opening: keep runs of at least `run` px (drops vertical features)
        dens = F.avg_pool2d(lh, self.dens_win, 1, self.dens_win // 2, count_include_pad=False)
        gate = ((dens - self.dens_lo) / (self.dens_hi - self.dens_lo)).clamp(0, 1)
        changed = F.avg_pool2d((out - x).abs().mean(1, keepdim=True), self.gate_win, 1, self.gate_win // 2, count_include_pad=False)
        gate = gate * (changed * self.gate_k).clamp(0, 1)
        m = _vmax(lh, 3) * gate                                        # include the strand's soft edges
        filled = -_vmax(-_vmax(out, self.k), self.k)                  # closing of the RGB output
        return out * (1 - m) + filled * m
