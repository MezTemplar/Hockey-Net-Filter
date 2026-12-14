import torch, cv2, numpy as np, torch.nn.functional as F
from netfilter.model import NetRemover
dev='cuda'
m = NetRemover().to(dev); m.load_state_dict(torch.load('ckpt/net_v3.pt')); m.eval()
bank = np.load('dataset/alpha_bank.npy'); torch.manual_seed(2)
im = cv2.imread('samples/b_300.png')[:, :, ::-1].copy(); t = torch.from_numpy(im).float().div(255).permute(2,0,1).to(dev)
c = torch.stack([t[:, 600:984, 100:484], t[:, 300:684, 700:1084], t[:, 650:1034, 1000:1384], t[:, 100:484, 1300:1684]])
a = torch.from_numpy(bank[[0, 700, 1500, 3000]]).float().div(255).unsqueeze(1).to(dev)
n = c * (1 - a) + 0.05 * a
with torch.no_grad(): o = m(n).clamp(0, 1)
g = torch.cat([torch.cat(list(n), 2), torch.cat(list(o), 2)], 1).permute(1, 2, 0).cpu().numpy()
cv2.imwrite('samples/real_alpha_eval.jpg', (g[..., ::-1] * 255).astype(np.uint8))
