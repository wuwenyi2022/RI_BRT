import torch, dgl
from fovnet import FOVNet

def make_g(n):
    src=[]; dst=[]
    for i in range(n-1): src += [i,i+1]; dst += [i+1,i]
    g=dgl.graph((src,dst), num_nodes=n)
    g.ndata['x_local']=torch.randn(n,10,10,7)
    g.ndata['vision_grids']=torch.randn(n,6,12,6)
    g.ndata['face_feat']=torch.randn(n,7)
    return g

g=dgl.batch([make_g(4), make_g(6)])
m=FOVNet(num_classes=8, vision=True, local_uv=True, use_face_feat=True, segmentation=True, backbone='transformer', transformer_layers=2, transformer_heads=4, transformer_hidden=64)
y=m(g)
print(y.shape, torch.isfinite(y).all().item())
