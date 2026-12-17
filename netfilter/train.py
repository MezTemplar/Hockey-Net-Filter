import torch, cv2, csv, time, random, sys, numpy as np, torch.nn.functional as F
from pathlib import Path
from netfilter.netsynth import apply_net, apply_net3d, motion_blur_kernel, motion_blur
import math
from netfilter.model import NetRemover, NetRemoverV5
import copy
dev = 'cuda'
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
NAME = sys.argv[2] if len(sys.argv) > 2 else 'net_v5'
INIT = sys.argv[3] if len(sys.argv) > 3 else None
import os
BS, CROP = int(os.environ.get('NF_BS', 12)), int(os.environ.get('NF_CROP', 384))
RW = float(os.environ.get('NF_ROPE_W', 6)); PREAL = float(os.environ.get('NF_PREAL', 0.6)); SMIN = float(os.environ.get('NF_SMIN', 0.6)); LR = float(os.environ.get('NF_LR', 6e-4))
GW = float(os.environ.get('NF_GAP_W', 0)); LFW = float(os.environ.get('NF_LF_W', 0)); GB = int(os.environ.get('NF_GAP_BS', 4))
rows = list(csv.DictReader(open(os.environ.get('NF_TILES', 'dataset/clean_tiles2.csv'))))
cache = {}
tiles = []
for r in rows:
    f = r['file']
    if f not in cache: cache[f] = cv2.imread(f)
    x, y = int(r['x']), int(r['y']); tiles.append(cache[f][y:y+512, x:x+512, ::-1].copy())
T = torch.from_numpy(np.stack(tiles)).to(dev).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,512,512
print('tiles', T.shape, flush=True)
def batch():
    idx = torch.randint(0, T.shape[0], (BS,), device=dev)
    x = T[idx].float() / 255
    s = random.uniform(max(0.8, CROP / 512 + 0.01), 1.3); sz = int(512 * s)
    x = F.interpolate(x, size=(sz, sz), mode='bilinear', align_corners=False, antialias=True)
    oy, ox = random.randint(0, sz - CROP), random.randint(0, sz - CROP)
    x = x[:, :, oy:oy+CROP, ox:ox+CROP]
    if random.random() < 0.5: x = x.flip(3)
    x = (x * torch.empty(BS, 1, 1, 1, device=dev).uniform_(0.8, 1.15)).clamp(0, 1)
    return x
real = []
for path, (y0, x0) in [('samples/a_900.png', (600, 500)), ('samples/a_60.png', (720, 0)), ('samples/a_300.png', (620, 1100)), ('samples/report1/r1_raw.png', (300, 1280)), ('samples/report1/r2_raw.png', (600, 900)), ('samples/report1/r8_raw.png', (560, 100)), ('samples/report1/r10_raw.png', (600, 300))]:
    im = cv2.imread(path)[y0:y0+288, x0:x0+512, ::-1].copy()
    real.append(torch.from_numpy(im).permute(2, 0, 1).float().div(255))
real = torch.stack(real).to(dev)
m = NetRemoverV5().to(dev)
if INIT: m.load_state_dict(torch.load(INIT)); print('init from', INIT)
m = m.to(memory_format=torch.channels_last)
ema = copy.deepcopy(m).eval()
for p_ in ema.parameters(): p_.requires_grad_(False)
if GW > 0:
    assert CROP == 384, 'gap loss needs NF_CROP=384'
    GAPI = torch.from_numpy(np.load('dataset/gap_img.npy')).to(dev).permute(0, 3, 1, 2).contiguous(); GAPM = torch.from_numpy(np.load('dataset/gap_mask.npy')).to(dev)
    print('gap tiles', GAPI.shape, flush=True)
BW_ = float(os.environ.get('NF_BAND_W', 0))
def band(x): y = x.mean(1, keepdim=True); return F.avg_pool2d(y, 5, 1, 2) - F.avg_pool2d(y, 25, 1, 12)   # brightness variation at 5-25 px: leftover mesh haze and hallucinated clouds
SW = float(os.environ.get('NF_STRAND_W', 0)); SB = int(os.environ.get('NF_STRAND_BS', 4))
if SW > 0:
    assert CROP == 384, 'strand loss needs NF_CROP=384'
    SI = torch.from_numpy(np.load('dataset/strand_img.npy')).to(dev).permute(0, 3, 1, 2).contiguous(); ST = torch.from_numpy(np.load('dataset/strand_tgt.npy')).to(dev).permute(0, 3, 1, 2).contiguous(); SM = torch.from_numpy(np.load('dataset/strand_mask.npy')).to(dev)
    print('strand tiles', SI.shape, flush=True)
banks = os.environ.get('NF_BANK', '').split(',')  # '' = mixed bank, 'rope' = rope-containing patches only
BANK = torch.from_numpy(np.concatenate([np.load(f'dataset/alpha_bank{"_" + b if b else ""}.npy') for b in banks])).to(dev)  # uint8 N,384,384
FG = torch.from_numpy(np.concatenate([np.load(f'dataset/fg_bank{"_" + b if b else ""}.npy') for b in banks])).to(dev)  # uint8 N,384,384,3 (BGR)
print('alpha bank', BANK.shape, flush=True)
P3D = float(os.environ.get('NF_P3D', 0)); PMB = float(os.environ.get('NF_PMB', 0))  # share of perspective-net samples / motion-blurred batches
KEEP = bool(os.environ.get('NF_KEEP_ROPE'))  # train to remove the mesh but leave the thick top rope in place
def rope_of(a, k=7):  # morphological opening: removes lines thinner than k px, keeps the rope
    e = -F.max_pool2d(-a, k, 1, k // 2)
    return F.max_pool2d(e, k, 1, k // 2)
ROPEB = torch.cat([(rope_of(BANK[i:i+256].float().div(255).unsqueeze(1)) * 255).byte().squeeze(1) for i in range(0, BANK.shape[0], 256)]) if KEEP else None
def real_alpha(n, h, w):
    idx = torch.randint(0, BANK.shape[0], (n,), device=dev)
    rb = ROPEB[idx].float().div(255).unsqueeze(1) if KEEP else BANK[idx].float().div(255).unsqueeze(1)
    a = torch.cat([BANK[idx].float().div(255).unsqueeze(1), rb, FG[idx].flip(-1).permute(0, 3, 1, 2).float().div(255)], 1)
    th = torch.empty(n, device=dev).uniform_(-1.0, 1.0); sc = torch.empty(n, device=dev).uniform_(SMIN, 2.2); sx = sc * torch.exp(torch.randn(n, device=dev) * 0.2)
    flip = (torch.rand(n, device=dev) < 0.5).float() * 2 - 1
    c, s = torch.cos(th) / sx, torch.sin(th) / sc
    theta = torch.stack([torch.stack([c * flip, -s, torch.empty(n, device=dev).uniform_(-0.3, 0.3)], 1), torch.stack([s * flip, c, torch.empty(n, device=dev).uniform_(-0.3, 0.3)], 1)], 1)
    g = F.affine_grid(theta, (n, 1, h, w), align_corners=False)
    r = F.grid_sample(a, g, mode='bilinear', padding_mode='zeros', align_corners=False).clamp(0, 1)
    return r[:, :1], r[:, 1:2], r[:, 2:]
def make_net(clean):
    n, _, h, w = clean.shape
    if KEEP: net_s, a_s, tgt_s = apply_net(clean, p_none=0.1, keep_rope=True)
    else: net_s, a_s = apply_net(clean, p_none=0.1); tgt_s = clean
    if P3D > 0:
        n3, a3, t3 = apply_net3d(clean, keep_rope=KEEP); sel = (torch.rand(n, 1, 1, 1, device=dev) < P3D).float()
        net_s, a_s, tgt_s = sel * n3 + (1 - sel) * net_s, sel * a3 + (1 - sel) * a_s, sel * t3 + (1 - sel) * tgt_s
    a_r, rope_r, fg_r = real_alpha(n, h, w)
    net_r = clean * (1 - a_r) + fg_r * a_r
    net_r = net_r + torch.randn_like(net_r) * 0.01 * torch.rand(n, 1, 1, 1, device=dev)
    tgt_r = clean * (1 - rope_r) + fg_r * rope_r if KEEP else clean
    use_r = (torch.rand(n, 1, 1, 1, device=dev) < PREAL).float()
    a = use_r * a_r + (1 - use_r) * a_s
    return (use_r * net_r + (1 - use_r) * net_s).clamp(0, 1), a, use_r * tgt_r + (1 - use_r) * tgt_s, None
opt = torch.optim.AdamW(m.parameters(), LR, weight_decay=0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.05)
Path('ckpt').mkdir(exist_ok=True); Path('samples/train').mkdir(exist_ok=True, parents=True)
def grad(x): return torch.cat([(x[..., :, 1:] - x[..., :, :-1]).flatten(1), (x[..., 1:, :] - x[..., :-1, :]).flatten(1)], 1)
t0 = time.time()
for step in range(1, STEPS + 1):
    clean = batch()
    net, a, tgt, rope_a = make_net(clean)
    if PMB > 0 and random.random() < PMB:  # camera motion smears the whole image, net included, so blur input and target alike
        hz = random.random() < float(os.environ.get('NF_MB_H', 0)); mk = motion_blur_kernel(random.uniform(6, 50) if hz else random.uniform(3, 25), random.gauss(0, 0.12) if hz else random.uniform(0, math.pi), dev); net, tgt = motion_blur(net, mk), motion_blur(tgt, mk)
    if GW > 0:
        gi = torch.randint(0, GAPI.shape[0], (GB,), device=dev); xr = GAPI[gi].float() / 255; mr = GAPM[gi].float().unsqueeze(1)
        if random.random() < 0.5: xr, mr = xr.flip(3), mr.flip(3)
        net_in = torch.cat([net, xr])
    else: net_in = net
    if SW > 0:
        si = torch.randint(0, SI.shape[0], (SB,), device=dev); xs, ts, ms = SI[si].float() / 255, ST[si].float() / 255, SM[si].float().unsqueeze(1)
        if random.random() < 0.5: xs, ts, ms = xs.flip(3), ts.flip(3), ms.flip(3)
        net_in = torch.cat([net_in, xs])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = m(net_in.contiguous(memory_format=torch.channels_last))
    out = out.float()
    if SW > 0: out_s = out[-SB:]; out = out[:-SB]
    if GW > 0: out, out_r = out[:BS], out[BS:]
    w = 1 + 6 * F.max_pool2d(a, 5, 1, 2).clamp(0, 1) + RW * F.max_pool2d((a > 0.7).float(), 5, 1, 2)
    if KEEP: w = 1 + float(os.environ.get('NF_MESH_W', 6)) * F.max_pool2d(a, 5, 1, 2).clamp(0, 1)
    l1 = ((out - tgt).abs() * w).mean()
    lg = (grad(out) - grad(tgt)).abs().mean()
    loss = l1 + 0.5 * lg
    if BW_ > 0: bm = F.max_pool2d(a, 15, 1, 7); band_l = ((band(out) - band(tgt)).abs() * bm).sum() / (bm.sum() + 1); loss = loss + BW_ * band_l
    if GW > 0:
        gap_l = ((out_r - xr).abs() * mr).sum() / (mr.sum() * 3 + 1)
        den = F.avg_pool2d(mr, 15, 1, 7); ref = F.avg_pool2d(xr * mr, 15, 1, 7) / den.clamp(min=1e-3); valid = (den > 0.1).float()
        lf_l = ((F.avg_pool2d(out_r, 15, 1, 7) - ref).abs() * valid).sum() / (valid.sum() * 3 + 1)
        loss = loss + GW * gap_l + LFW * lf_l
    if SW > 0:
        mw = ms; strand_l = ((out_s - ts).abs() * mw).sum() / (mw.sum() * 3 + 1); loss = loss + SW * strand_l
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), m.parameters()): pe.lerp_(pm, 1 - 0.999)
    if step % 100 == 0: print(step, f'{loss.item():.4f}', f'band {band_l.item() if BW_ > 0 else 0:.4f} gap {gap_l.item() if GW > 0 else 0:.4f} strand {strand_l.item() if SW > 0 else 0:.4f}', f'{time.time()-t0:.0f}s', flush=True)
    if step % 1000 == 0 or step == STEPS:
        torch.save(ema.state_dict(), f'ckpt/{NAME}.pt')
        if os.environ.get('NF_SNAP'): Path('ckpt/snap').mkdir(exist_ok=True); torch.save(ema.state_dict(), f'ckpt/snap/{NAME}_{step:06d}.pt')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            o = ema(real).float().clamp(0, 1)
        g = torch.cat([torch.cat(list(real), 2), torch.cat(list(o), 2)], 1).permute(1, 2, 0).cpu().numpy()
        cv2.imwrite(f'samples/train/{NAME}_{step:06d}.jpg', (g[..., ::-1] * 255).astype(np.uint8))
