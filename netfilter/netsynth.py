"""Procedural net-over-scene renderer (GPU, torch). Produces alpha + colour layer for a dark net
(thick top rope + mesh) so clean frames can be turned into (netted, clean) training pairs."""
import math, torch, torch.nn.functional as F


def _u(n, lo, hi, dev):
    return torch.rand(n, device=dev) * (hi - lo) + lo


def _smooth_noise(n, h, w, cells, dev):
    g = torch.randn(n, 1, cells, cells, device=dev)
    return F.interpolate(g, size=(h, w), mode='bicubic', align_corners=False)


def render_net(n, h, w, dev='cuda', scale=None, p_none=0.15, return_rope=False):
    """Returns alpha (n,1,h,w) in [0,1] and colour (n,3,1,1) of the net layer.
    scale: optional (n,) tensor ~ zoom factor (1.0 = line spacing ~25px)."""
    ys = torch.arange(h, device=dev).float().view(1, h, 1).expand(n, h, w)
    xs = torch.arange(w, device=dev).float().view(1, 1, w).expand(n, h, w)
    zs = scale if scale is not None else _u(n, 0.35, 1.8, dev)
    zs = zs.view(n, 1, 1)

    # boundary (rope centre line): signed distance db >0 inside net
    big = torch.rand(n, device=dev) < 0.15
    th = torch.where(big, _u(n, -1.3, 1.3, dev), _u(n, -0.35, 0.35, dev)).view(n, 1, 1)
    cx = _u(n, 0.0, 1.0, dev).view(n, 1, 1) * w
    cy = _u(n, 0.4, 0.9, dev).view(n, 1, 1) * h
    flip = (torch.rand(n, 1, 1, device=dev) < 0.5).float() * 2 - 1
    nx, ny = -torch.sin(th) * flip * 0 + torch.sin(th) * 0, torch.cos(th)  # mesh lies below line
    # signed distance to a line through (cx,cy) with direction (cos th, sin th); normal pointing "down"
    dx, dy = torch.cos(th), torch.sin(th)
    db = -(xs - cx) * dy + (ys - cy) * dx
    wav_a = _u(n, 0, 5, dev).view(n, 1, 1) * zs * (torch.rand(n,1,1,device=dev)<0.3).float()
    wav_l = _u(n, 100, 400, dev).view(n, 1, 1)
    wav_p = _u(n, 0, 6.28, dev).view(n, 1, 1)
    along = (xs - cx) * dx + (ys - cy) * dy
    db = db + wav_a * torch.sin(along / wav_l * 6.28 + wav_p)
    db = db + 1.2 * _smooth_noise(n, h, w, 24, dev)[:, 0] * _u(n, 0.4, 2.5, dev).view(n, 1, 1) * zs  # ragged edge

    rope_w = _u(n, 8, 32, dev).view(n, 1, 1) * zs
    rope_soft = _u(n, 0.6, 2.0, dev).view(n, 1, 1)
    rope_a = _u(n, 0.93, 1.0, dev).view(n, 1, 1)
    rope = torch.sigmoid(db / rope_soft) * torch.sigmoid((rope_w - db) / rope_soft) * rope_a
    rope = rope * (1 - 0.12 * torch.relu(torch.randn(n, 1, 1, device=dev) * 0 + F.interpolate(torch.randn(n, 1, h // 3 + 1, w // 3 + 1, device=dev), size=(h, w), mode='bilinear')[:, 0]))
    mesh_on = torch.sigmoid((db - rope_w * 0.7) / 1.5)

    # mesh: warped, perspective-scaled grid
    phi = th + _u(n, -0.08, 0.08, dev).view(n, 1, 1)
    sh = _u(n, 14, 38, dev).view(n, 1, 1) * zs
    sv = sh * _u(n, 0.7, 1.4, dev).view(n, 1, 1)
    persp = 1 + _u(n, -0.25, 0.5, dev).view(n, 1, 1) * (ys - cy) / h
    wx = (_smooth_noise(n, h, w, 5, dev)[:, 0] * _u(n, 0, 1.5, dev).view(n, 1, 1) * zs)
    wy = (_smooth_noise(n, h, w, 5, dev)[:, 0] * _u(n, 0, 1.5, dev).view(n, 1, 1) * zs)
    px, py = xs - cx + wx, ys - cy + wy
    u = (px * torch.cos(phi) + py * torch.sin(phi)) / (sv * persp)
    v = (-px * torch.sin(phi) + py * torch.cos(phi)) / (sh * persp)

    def lines(coord, spacing, width, peak):
        d = (coord - torch.round(coord)).abs() * spacing * persp   # px distance to nearest line
        sig = (width / 2).clamp(min=0.35)
        return peak * torch.exp(-0.5 * (d / sig) ** 2)

    wide = (torch.rand(n, 1, 1, device=dev) < 0.25).float()  # blurry-vertical-band look
    wv = torch.where(wide > 0, _u(n, 3.5, 9, dev).view(n, 1, 1), _u(n, 0.9, 3.5, dev).view(n, 1, 1)) * zs.clamp(max=1.4)
    pv = torch.where(wide > 0, _u(n, 0.15, 0.4, dev).view(n, 1, 1), _u(n, 0.55, 1.0, dev).view(n, 1, 1))
    wh = _u(n, 0.8, 3.2, dev).view(n, 1, 1) * zs.clamp(max=1.4)
    ph = _u(n, 0.4, 1.0, dev).view(n, 1, 1)
    av = lines(u, sv, wv, pv)
    ah = lines(v, sh, wh, ph)
    mesh = (1 - (1 - av) * (1 - ah)) * mesh_on
    alpha = 1 - (1 - mesh) * (1 - rope)
    alpha = torch.stack([alpha, rope], 1)  # channel 0: whole net, channel 1: rope only
    sig = float(_u(1, 0.0, 1.2, 'cpu'))
    if sig > 0.15:
        k = int(sig * 3) * 2 + 1
        ker = torch.exp(-0.5 * (torch.arange(k, device=dev).float() - k // 2) ** 2 / sig ** 2)
        ker = (ker / ker.sum())
        alpha = F.conv2d(F.pad(alpha, (k // 2, k // 2, 0, 0), mode='replicate'), ker.view(1, 1, 1, k).expand(2, 1, 1, k), groups=2)
        alpha = F.conv2d(F.pad(alpha, (0, 0, k // 2, k // 2), mode='replicate'), ker.view(1, 1, k, 1).expand(2, 1, k, 1), groups=2)
    # colour: black..navy/purple
    base = _u(n, 0.01, 0.12, dev).view(n, 1)
    tint = torch.rand(n, 1, device=dev) < 0.2
    tintc = torch.stack([_u(n, 0, 0.08, dev), _u(n, 0, 0.08, dev), _u(n, 0.05, 0.22, dev)], 1)
    col = (base.expand(n, 3) + tint.float() * tintc).clamp(0, 1).view(n, 3, 1, 1)
    alpha = alpha.clamp(0, 1)
    return (alpha, col) if return_rope else (alpha[:, :1], col)


def apply_net(clean, p_none=0.15, scale=None, noise=0.01, keep_rope=False):
    """clean: (n,3,h,w) float 0..1 on device. Returns netted, alpha (and, with keep_rope, the target that still contains the rope)."""
    n, _, h, w = clean.shape
    a, col = render_net(n, h, w, clean.device, scale, return_rope=keep_rope)
    none = (torch.rand(n, 1, 1, 1, device=clean.device) < p_none).float()
    a = a * (1 - none)
    out = clean * (1 - a[:, :1]) + col * a[:, :1]
    if noise > 0:
        out = out + torch.randn_like(out) * noise * torch.rand(n, 1, 1, 1, device=clean.device)
    if keep_rope: return out.clamp(0, 1), a[:, :1], clean * (1 - a[:, 1:]) + col * a[:, 1:]
    return out.clamp(0, 1), a
