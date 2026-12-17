"""Scores a model on every reported frame in samples/report1/r*_raw.png.
  net energy : thin-dark-line (5x5 blackhat) energy left in the lower 70% of the frame, out/raw (lower = more net removed)
  sticks kept: fraction of the dark stick pixels in r16 that are still dark (1.00 = untouched; below about 0.9 means sticks are being repainted)
  cloudiness : mid-frequency (4-20 px) brightness variation in the repainted regions (lower = smoother ice)
  collateral : mean |out-in| in the top 25% of the frame (ceiling, glass - should stay near 0.5)
usage: python tools/validate_all.py <ckpt.pt> [cal]"""
import torch, cv2, numpy as np, sys, glob, os, re
sys.path.insert(0, '.')
from netfilter.model import NetRemoverV5, Calibrated
ck = sys.argv[1]; m = NetRemoverV5().cuda().eval(); m.load_state_dict(torch.load(ck))
if len(sys.argv) > 2: m = Calibrated(m, gf_eps=float(os.environ.get('NF_GF_EPS', 0.0)), gf_r=int(os.environ.get('NF_GF_R', 12)), lf_eps=float(os.environ.get('NF_LF_EPS', 0.02)), lf_r=int(os.environ.get('NF_LF_R', 5)), lf_scale=int(os.environ.get('NF_LF_S', 8))).cuda().eval()
base_m = m; PASSES = int(os.environ.get('NF_PASSES', 1))
m = (lambda x: base_m(x)) if PASSES == 1 else (lambda x: [x := base_m(x) for _ in range(PASSES)][-1])
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)); ratios, colls = [], []; line = []; stick = None; clouds = []
STICKS = [(slice(450, 520), slice(140, 290)), (slice(565, 600), slice(345, 590))]   # two hockey sticks in r16 (open ice, must stay)
for f in sorted([p for p in glob.glob('samples/report1/r*_raw.png') if re.fullmatch(r'r\d+_raw\.png', os.path.basename(p))], key=lambda p: int(os.path.basename(p)[1:].split('_')[0])):
    im = cv2.imread(f); t = torch.from_numpy(im[:, :, ::-1].copy()).float().div(255).permute(2, 0, 1)[None].cuda()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): o = m(t).float().clamp(0, 1)
    out = (o[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
    bh = lambda a: cv2.morphologyEx(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.MORPH_BLACKHAT, K5).astype(np.float32)[int(0.3 * 1080):].mean()
    if os.path.basename(f) == 'r16_raw.png':
        g0 = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); g1 = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY); k = [((g1[b] < 130) & (g0[b] < 100)).sum() / max((g0[b] < 100).sum(), 1) for b in STICKS]; stick = float(np.mean(k))
    gy = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32); chg = cv2.GaussianBlur(np.abs(gy - cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)), (0, 0), 12) > 6
    band = np.abs(cv2.GaussianBlur(gy, (0, 0), 4) - cv2.GaussianBlur(gy, (0, 0), 20)); clouds.append(float(band[chg].mean()) if chg.sum() > 20000 else float('nan'))
    r = bh(out) / max(bh(im), 1e-3); c = np.abs(out.astype(np.float32) - im)[:270].mean()
    ratios.append(r); colls.append(c); line.append(f"{os.path.basename(f)[:3].strip('_')}:{r:.2f}")
print(f"{ck}: net energy left (mean {np.mean(ratios):.3f}) " + ' '.join(line) + f" | collateral mean {np.mean(colls):.2f} max {np.max(colls):.2f}" + (f" | sticks kept {stick:.2f}" if stick is not None else "") + f" | cloudiness {np.nanmean(clouds):.2f}")
