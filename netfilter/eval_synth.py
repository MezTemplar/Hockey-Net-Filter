import torch, cv2, numpy as np
from netfilter.netsynth import apply_net
from netfilter.model import NetRemover
m = NetRemover().cuda(); m.load_state_dict(torch.load('ckpt/net_v1.pt')); m.eval()
im = cv2.imread('samples/b_300.png')[:, :, ::-1].copy()
t = torch.from_numpy(im).float().div(255).permute(2, 0, 1).cuda()
c = torch.stack([t[:, 300:684, 600:984], t[:, 100:484, 1000:1384], t[:, 500:884, 100:484], t[:, 0:384, 700:1084]])
torch.manual_seed(5); n, a = apply_net(c, p_none=0)
with torch.no_grad(): o = m(n).clamp(0, 1)
g = torch.cat([torch.cat(list(n), 2), torch.cat(list(o), 2)], 1).permute(1, 2, 0).cpu().numpy()
cv2.imwrite('samples/synth_eval.jpg', (g[..., ::-1] * 255).astype(np.uint8))
