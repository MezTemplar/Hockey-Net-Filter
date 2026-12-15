import torch, sys
from netfilter.model import NetRemover, NetRemoverV5, Calibrated
# usage: python -m netfilter.export_onnx <ckpt.pt> [height width] [arch v4|v5|v5c]   (v5c = v5 + brightness calibration)
ck = sys.argv[1] if len(sys.argv) > 1 else 'ckpt/net_v5.pt'
H = int(sys.argv[2]) if len(sys.argv) > 2 else 1080
W = int(sys.argv[3]) if len(sys.argv) > 3 else 1920
arch = sys.argv[4] if len(sys.argv) > 4 else 'v5'
out = ck.replace('.pt', f'_{H}{"c" if arch == "v5c" else ""}.onnx')
m = (NetRemover() if arch == 'v4' else NetRemoverV5()); m.load_state_dict(torch.load(ck, map_location='cpu'))
if arch == 'v5c': m = Calibrated(m)
m = m.half().eval()
torch.onnx.export(m, torch.zeros(1, 3, H, W).half(), out, input_names=['input'], output_names=['output'], opset_version=17, dynamo=False)
print('exported', out)
