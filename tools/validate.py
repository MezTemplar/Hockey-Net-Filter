"""Validation on the two reported moments (samples/report1/r1_raw.png = 00:06:48:53, r2_raw.png = 00:09:18:43 of recording a).
  collateral : mean |out-in| in a region with no near-side net (should be small)
  bias       : output brightness in the net area minus brightness of the pixels the net doesn't touch (should be ~0)
  mesh left  : remaining thin-line energy in the net below the rope, as a fraction of the raw frame (should be small)
  rope       : still-dark pixels (<90) among the rope/mesh pixels the v4 reference removes (should be ~0)
usage: python tools/validate.py <ckpt.pt> [v4|v5] [cal]"""
import torch, cv2, numpy as np, sys
sys.path.insert(0, '.')
from netfilter.model import NetRemover, NetRemoverV5, Calibrated
ck = sys.argv[1]; arch = sys.argv[2] if len(sys.argv) > 2 else 'v5'; cal = len(sys.argv) > 3
m = (NetRemover() if arch == 'v4' else NetRemoverV5()).cuda().eval(); m.load_state_dict(torch.load(ck))
if cal: m = Calibrated(m).cuda().eval()
K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)); res = {}
import os
def rope_region(name, im):
    # dark net pixels (< 90) that the v4 reference model removes (>= 120): rope + dense mesh, but never players
    f = f'samples/report1/{name}_ropemask.npy'
    if not os.path.exists(f):
        ref = NetRemover().cuda().eval(); ref.load_state_dict(torch.load('ckpt/net_v4.pt'))
        t = torch.from_numpy(im[:, :, ::-1].copy()).float().div(255).permute(2, 0, 1)[None].cuda()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): o = ref(t).float().clamp(0, 1)
        np.save(f, ((im.mean(2) < 90) & ((o[0].permute(1, 2, 0).cpu().numpy() * 255).mean(2) >= 120)))
    return np.load(f)
MESH = {'r2': (slice(800, 1060), slice(200, 1700)), 'r4': (slice(990, 1075), slice(1100, 1900))}   # net mesh below the rope
for name, free, net_rows, rope_box in (('r1', (slice(0, 430), slice(0, 900)), None, (slice(170, 470), slice(1380, 1920))), ('r2', (slice(0, 640), slice(0, 1920)), (880, 1080), (slice(690, 745), slice(0, 1650))), ('r4', (slice(0, 600), slice(0, 1920)), None, (slice(800, 900), slice(0, 1920)))):
    im = cv2.imread(f'samples/report1/{name}_raw.png'); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    t = torch.from_numpy(im[:, :, ::-1].copy()).float().div(255).permute(2, 0, 1)[None].cuda()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): o = m(t).float().clamp(0, 1)
    out = (o[0].permute(1, 2, 0).cpu().numpy() * 255); raw = im[:, :, ::-1].astype(np.float32); d = np.abs(out - raw).mean(2)
    if name in MESH:
        bhf = lambda a: cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_BLACKHAT, K5).astype(np.float32)[MESH[name]].mean()
        res[name + '_mesh'] = bhf(out.mean(2)) / max(bhf(raw.mean(2)), 1e-3)
    res[name + '_coll'] = d[free].mean(); rm = rope_region(name, im); res[name + '_rope'] = int(((out.mean(2) < 90) & rm).sum()); res[name + '_ropeN'] = int(rm.sum())
    if net_rows:
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, K5); gap = (1 - cv2.dilate((bh > 10).astype(np.uint8), np.ones((5, 5), np.uint8))) > 0
        sl = (slice(*net_rows), slice(1250, 1750)); res['bias'] = out.mean(2)[sl].mean() - raw.mean(2)[sl][gap[sl]].mean()
print(f"{ck} {'cal' if cal else '   '}: collateral r1 {res['r1_coll']:.2f} r2 {res['r2_coll']:.2f} r4 {res['r4_coll']:.2f} | bias {res['bias']:+.1f} | mesh left (fraction) r2 {res['r2_mesh']:.2f} r4 {res['r4_mesh']:.2f} | rope px left r1 {res['r1_rope']}/{res['r1_ropeN']} r2 {res['r2_rope']}/{res['r2_ropeN']}")
