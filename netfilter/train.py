import torch, cv2, csv, time, random, sys, numpy as np, torch.nn.functional as F
from pathlib import Path
from netfilter.netsynth import apply_net
from netfilter.model import NetRemover
dev = 'cuda'
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
BS, CROP = 12, 384
rows = list(csv.DictReader(open('dataset/clean_tiles.csv')))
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
    s = random.uniform(0.8, 1.3); sz = int(512 * s)
    x = F.interpolate(x, size=(sz, sz), mode='bilinear', align_corners=False, antialias=True)
    oy, ox = random.randint(0, sz - CROP), random.randint(0, sz - CROP)
    x = x[:, :, oy:oy+CROP, ox:ox+CROP]
    if random.random() < 0.5: x = x.flip(3)
    x = (x * torch.empty(BS, 1, 1, 1, device=dev).uniform_(0.8, 1.15)).clamp(0, 1)
    return x
real = []
for n, (y0, x0) in {'a_900': (600, 500), 'a_60': (720, 0), 'a_300': (620, 1100), 'a_600': (600, 200)}.items():
    im = cv2.imread(f'samples/{n}.png')[y0:y0+360, x0:x0+640, ::-1].copy()
    real.append(torch.from_numpy(im).permute(2, 0, 1).float().div(255))
real = torch.stack(real).to(dev)
m = NetRemover().to(dev)
if len(sys.argv) > 2: m.load_state_dict(torch.load(sys.argv[2])); print('init from', sys.argv[2])
m = m.to(memory_format=torch.channels_last)
BANK = torch.from_numpy(np.load('dataset/alpha_bank.npy')).to(dev)  # uint8 N,384,384
FG = torch.from_numpy(np.load('dataset/fg_bank.npy')).to(dev)  # uint8 N,384,384,3 (BGR)
print('alpha bank', BANK.shape, flush=True)
def real_alpha(n, h, w):
    idx = torch.randint(0, BANK.shape[0], (n,), device=dev)
    a = torch.cat([BANK[idx].float().div(255).unsqueeze(1), FG[idx].flip(-1).permute(0, 3, 1, 2).float().div(255)], 1)
    th = torch.empty(n, device=dev).uniform_(-0.6, 0.6); sc = torch.empty(n, device=dev).uniform_(0.7, 1.5)
    flip = (torch.rand(n, device=dev) < 0.5).float() * 2 - 1
    c, s = torch.cos(th) / sc, torch.sin(th) / sc
    theta = torch.stack([torch.stack([c * flip, -s, torch.empty(n, device=dev).uniform_(-0.3, 0.3)], 1), torch.stack([s * flip, c, torch.empty(n, device=dev).uniform_(-0.3, 0.3)], 1)], 1)
    g = F.affine_grid(theta, (n, 1, h, w), align_corners=False)
    r = F.grid_sample(a, g, mode='bilinear', padding_mode='zeros', align_corners=False).clamp(0, 1)
    return r[:, :1], r[:, 1:]
def make_net(clean):
    n, _, h, w = clean.shape
    net_s, a_s = apply_net(clean, p_none=0.1)
    a_r, fg_r = real_alpha(n, h, w)
    net_r = clean * (1 - a_r) + fg_r * a_r
    net_r = net_r + torch.randn_like(net_r) * 0.01 * torch.rand(n, 1, 1, 1, device=dev)
    use_r = (torch.rand(n, 1, 1, 1, device=dev) < 0.6).float()
    return (use_r * net_r + (1 - use_r) * net_s).clamp(0, 1), use_r * a_r + (1 - use_r) * a_s
opt = torch.optim.AdamW(m.parameters(), 4e-4, weight_decay=0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=STEPS, pct_start=0.05)
Path('ckpt').mkdir(exist_ok=True); Path('samples/train').mkdir(exist_ok=True, parents=True)
def grad(x): return torch.cat([(x[..., :, 1:] - x[..., :, :-1]).flatten(1), (x[..., 1:, :] - x[..., :-1, :]).flatten(1)], 1)
t0 = time.time()
for step in range(1, STEPS + 1):
    clean = batch()
    net, a = make_net(clean)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = m(net.contiguous(memory_format=torch.channels_last))
    out = out.float()
    w = 1 + 6 * F.max_pool2d(a, 5, 1, 2).clamp(0, 1)
    l1 = ((out - clean).abs() * w).mean()
    lg = (grad(out) - grad(clean)).abs().mean()
    loss = l1 + 0.5 * lg
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
    if step % 100 == 0: print(step, f'{loss.item():.4f}', f'{time.time()-t0:.0f}s', flush=True)
    if step % 1000 == 0 or step == STEPS:
        torch.save(m.state_dict(), 'ckpt/net_v4.pt')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            o = m(real).float().clamp(0, 1)
        g = torch.cat([torch.cat(list(real), 2), torch.cat(list(o), 2)], 1).permute(1, 2, 0).cpu().numpy()
        cv2.imwrite(f'samples/train/real_{step:06d}.jpg', (g[..., ::-1] * 255).astype(np.uint8))
