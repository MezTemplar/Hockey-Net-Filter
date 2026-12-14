import torch, cv2, numpy as np
from netfilter.netsynth import apply_net
img = cv2.imread('samples/b_300.png')[:, :, ::-1].copy()
t = torch.from_numpy(img).float().div(255).permute(2,0,1).cuda()
c = t[:, 300:812, 600:1112].unsqueeze(0).repeat(8,1,1,1)
c2 = t[:, 0:512, 100:612].unsqueeze(0).repeat(8,1,1,1)
c = torch.cat([c,c2])
torch.manual_seed(1)
o,a = apply_net(c, p_none=0)
g = o.permute(0,2,3,1).cpu().numpy()
rows=[np.concatenate(list(g[i*4:(i+1)*4]),1) for i in range(4)]
cv2.imwrite('samples/synth_sheet.jpg',(np.concatenate(rows,0)[:,:,::-1]*255).astype(np.uint8))
