import torch, cv2, numpy as np, sys
from netfilter.model import NetRemoverV5, Calibrated
# usage: python -m netfilter.eval_full <ckpt.pt> <frame>... <out.jpg>   (set NF_CAL=1 to apply the brightness calibration)
import os
ck = sys.argv[1]; files = sys.argv[2:-1]; out = sys.argv[-1]
m = NetRemoverV5().cuda().eval(); m.load_state_dict(torch.load(ck))
if os.environ.get('NF_CAL'): m = Calibrated(m).cuda().eval()
rows = []
for f in files:
    im = cv2.imread(f)[:, :, ::-1].copy(); t = torch.from_numpy(im).float().div(255).permute(2, 0, 1)[None].cuda()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16): o = m(t).float().clamp(0, 1)
    o = (o[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    rows.append(np.concatenate([cv2.resize(im, (960, 540), interpolation=cv2.INTER_AREA), cv2.resize(o, (960, 540), interpolation=cv2.INTER_AREA)], 1))
cv2.imwrite(out, np.concatenate(rows, 0)[:, :, ::-1])
