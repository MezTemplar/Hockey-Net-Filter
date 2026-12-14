import torch, sys
from netfilter.model import NetRemover
ck = sys.argv[1] if len(sys.argv) > 1 else 'ckpt/net_v2.pt'
out = ck.replace('.pt', '.onnx')
m = NetRemover(); m.load_state_dict(torch.load(ck, map_location='cpu')); m = m.half().eval()
x = torch.zeros(1, 3, 1080, 1920).half()
torch.onnx.export(m, x, out, input_names=['input'], output_names=['output'], opset_version=17, dynamo=False)
print('exported', out)
