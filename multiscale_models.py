"""Pinned author architectures adapted to the common sparse-error operator.

No clean photograph or true corruption is an inference argument.
The backprojection interface is lossless because H H^T = I.
All source-level compatibility repairs are enumerated in ADAPTATIONS.
"""
from __future__ import annotations
import ast, collections.abc, copy, math, numbers, types, typing
from itertools import repeat
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F, init
import torch.utils.checkpoint as cp
from einops import rearrange
from einops.layers.torch import Rearrange, Reduce
from timm.layers import trunc_normal_, DropPath, to_2tuple

HERE=Path(__file__).resolve().parent
VENDOR=HERE/'vendor'
METHODS = ('cppnet', 'hunet')
LABELS=dict(fsoinet='FSOINet',octuf='OCTUF',mapun='MAPUN',transcs='TransCS',dgunet='DGUNet',cppnet='CPP-Net',ufcnet='UFC-Net',hunet='HUNet',cstunet='CST-UNet',proxunroll='HQS-ProxUnroll',alepom='ALePOM',proposed='Proposed')
ADAPTATIONS={
 'fsoinet':['16 native feature-space stages; sensing geometry 32 -> 16; fixed H; ignore constant sensor-orthogonality output'],
 'octuf':['10 native stages, 32 feature channels; sensing geometry 32 -> 16; fixed H'],
 'mapun':['20 native stages, 32 channels, SFT and ConvLSTM retained; sensing geometry 33 -> 16; direct observed-measurement input'],
 'transcs':['6 native hybrid stages; physical sensing blocks 32 -> 16; 32x32 context and 8x8 transformer tokens retained; Q remains trainable; register upstream unregistered scalar weights'],
 'dgunet':['Official deblocking CS variant; grayscale input/output; 5 recurrent body stages plus first/final stages; physical block 16; fixed H; final output used'],
 'cppnet':['Native depth 8 and dim 32; override sampling-matrix file loader with fixed H and 16-pixel physical blocks'],
 'ufcnet':['Native 10 stages and 32 features; retain 32x32 patch operator as exact block-diagonal composition of four common 16x16 operators; replace scalar Python min with equivalent torch.clamp'],
 'hunet':['Native seven stages of depth six, embedding 48; 32x32 feature context; physical sampling stride 16; fixed H; configuration supplied without running upstream CLI parser'],
 'cstunet':['Native four MPR body stages plus first/final stages; grayscale input/output; fixed H and 16-pixel blocks; np.int compatibility; restore self.cons1 parameter explicitly shown commented in author PP.__init__ (initial value 0.4)'],
 'proxunroll':['Native six HQS stages and full shared SwinConvNet (dim48, enc/dec 2,2,2); substitute common nonseparable H for upstream learned separable imaging operator; original proximal-trajectory loss retained; no clean target in inference'],
}

class Geometry(ast.NodeTransformer):
    def __init__(self,methods): self.methods=methods; self.active=False
    def visit_ClassDef(self,node):
        old=self.active
        for child in node.body:
            if isinstance(child,(ast.FunctionDef,ast.AsyncFunctionDef)):
                self.active=(node.name,child.name) in self.methods
                self.visit(child)
        self.active=old
        return node
    def visit_FunctionDef(self,node):
        old=self.active
        if ('',node.name) in self.methods:self.active=True
        self.generic_visit(node);self.active=old;return node
    def visit_Constant(self,node):
        if self.active and type(node.value) is int and node.value in (32,33,1024,1089):
            value=16 if node.value in (32,33) else 256
            return ast.copy_location(ast.Constant(value),node)
        return node

def definitions(path,extra=None,geometry=(),device_methods=(),device=None):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
    tree.body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
    tree=Geometry(set(geometry)).visit(tree)
    class DeviceAlloc(ast.NodeTransformer):
        active=False
        def visit_ClassDef(self,node):
            for child in node.body:
                if isinstance(child,ast.FunctionDef):
                    self.active=(node.name,child.name) in device_methods
                    self.visit(child)
            self.active=False
            return node
        def visit_Call(self,node):
            self.generic_visit(node)
            if not self.active:return node
            if (isinstance(node.func,ast.Attribute) and node.func.attr=='to' and isinstance(node.func.value,ast.Call)
                and isinstance(node.func.value.func,ast.Attribute) and node.func.value.func.attr=='tensor'):
                call=node.func.value
                if call.args and isinstance(call.args[0],ast.List) and not call.args[0].elts:
                    return ast.copy_location(ast.parse('x.new_empty((x.shape[0], x.shape[1], 0))',mode='eval').body,node)
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='torch' and node.func.attr in ('zeros','eye'):
                if not any(k.arg=='device' for k in node.keywords):node.keywords.append(ast.keyword('device',ast.Constant(str(device))))
            return node
    tree=DeviceAlloc().visit(tree)
    class Compat(ast.NodeTransformer):
        def visit_Attribute(self,node):
            if isinstance(node.value,ast.Name) and node.value.id=='np' and node.attr=='int':
                return ast.copy_location(ast.Name('int',ast.Load()),node)
            return self.generic_visit(node)
    tree=Compat().visit(tree)
    ns=dict(torch=torch,nn=nn,F=F,init=init,np=np,math=math,numbers=numbers,copy=copy,
            cp=cp,rearrange=rearrange,Rearrange=Rearrange,Reduce=Reduce,trunc_normal_=trunc_normal_,
            DropPath=DropPath,to_2tuple=to_2tuple,prod=math.prod,Tuple=typing.Tuple,repeat=repeat,
            container_abcs=collections.abc,Module=nn.Module,_pair=lambda x:(x,x) if isinstance(x,int) else x,
            register_model=lambda x:x)
    ns.update(extra or {})
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),ns)
    return types.SimpleNamespace(**ns)

class ObservedAdapter(nn.Module):
    def __init__(self,network,H,direct=False):
        super().__init__();self.network=network;self.direct=direct
        self.register_buffer('H',H.detach().clone().reshape(-1,1,16,16))
    def forward(self,y):
        result=self.network(y if self.direct else F.conv_transpose2d(y,self.H,stride=16))
        return result[0] if isinstance(result,(tuple,list)) else result



def make_model(method, H, context=32):
    H = H.detach()
    ratio = H.shape[0] / H.shape[1]
    if method == 'cppnet':
        up=definitions(VENDOR/'cppnet/CPP.py')
        class CommonCPP(up.CPP):
            def load_sampling_matrix(self):return H.detach().cpu().numpy()
        net=CommonCPP(ratio,block_size=16,dim=32,depth=8)
        net.A.requires_grad_(False)
    elif method == 'hunet':
        cfg=types.SimpleNamespace(para=types.SimpleNamespace(embed_dim=48,patch_size=16,rate=ratio,device=str(H.device)))
        ops=definitions(VENDOR/'hunet/models/common/ops.py')
        utils=definitions(VENDOR/'hunet/models/common/utils.py',extra=vars(ops))
        mixed=definitions(VENDOR/'hunet/models/common/mixed_attn_block_efficient.py',extra={**vars(ops),**vars(utils)})
        extra={**vars(ops),**vars(utils),**vars(mixed),'config':cfg,
               'OmegaConf':types.SimpleNamespace(create=lambda d:types.SimpleNamespace(**d))}
        up=definitions(VENDOR/'hunet/models/networks/mynet.py',extra=extra,device_methods={('HUNet','forward_features')},device=H.device)
        net=up.HUNet(patch_size=context,embed_dim=48)
        net.patch_size=16;net.n_input=len(H)
        net.Phiweight=nn.Parameter(H.clone().reshape(-1,1,16,16),requires_grad=False)
    else:
        raise KeyError(method)
    return ObservedAdapter(net,H).to(H.device)
