"""Full upstream USB-Net and NesTD-Net with a shared physical sensor."""
from __future__ import annotations
import ast
import types
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn import init
from timm.layers import DropPath, trunc_normal_
from einops.layers.torch import Rearrange
VENDOR = Path(__file__).resolve().parent / 'vendor'

def definitions(path, extra=None):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    namespace = dict(torch=torch, nn=nn, F=F, np=np, init=init, LA=torch.linalg, trunc_normal_=trunc_normal_, DropPath=DropPath, register_model=lambda function: function, Rearrange=Rearrange, Dataset=torch.utils.data.Dataset)
    namespace.update(extra or {})
    exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), namespace)
    return types.SimpleNamespace(**namespace)

class USBMeasurements(nn.Module):

    def __init__(self, phi, block):
        super().__init__()
        norm = definitions(VENDOR / 'USBNet/USB-Net-ICS/utils/utils.py')
        upstream = definitions(VENDOR / 'USBNet/USB-Net-ICS/USBNet.py', extra={'LayerNorm': norm.LayerNorm})

        class SharedSensor(upstream.USBNet):

            def load_sampling_matrix(self):
                return phi.detach().cpu().numpy()
        self.network = SharedSensor(len(phi) / phi.shape[1], block_size=block, dim=32, depth=8)
        self.network.A.requires_grad_(False)

    def forward(self, y):
        net = self.network
        x_init = F.conv_transpose2d(y, net.A, stride=net.block_size)
        dk, bk = (torch.zeros_like(x_init), torch.zeros_like(x_init))
        xk_i, intermediates = (x_init, [])
        xk = net.pre(x_init)
        for i in range(net.depth):
            xk_i, dk, bk = net.iters[i](net.A, xk_i, dk, bk, y)
            xk = xk + net.blocks0[i](xk_i)
            xk = net.blocks1[i](xk)
            xk_i = net.blocks2[i](xk)
            intermediates.append(xk_i)
        intermediates = net.mid(torch.cat(intermediates, dim=1))
        return net.post(torch.cat([xk, intermediates], dim=1))

class NesTDMeasurements(nn.Module):

    def __init__(self, phi, block):
        super().__init__()
        upstream = definitions(VENDOR / 'NesTD-Net/model.py')

        class SharedSensor(upstream.NesTDNet):

            def load_sampling_matrix(self, ratio):
                return phi.detach().cpu().numpy()

            def sampling(self, x):
                if not hasattr(self, 'observed'):
                    return super().sampling(x)
                y = self.observed
                return y.permute(3, 2, 0, 1).reshape(-1, y.shape[1]).T
        self.network = SharedSensor(len(phi) / phi.shape[1], imsize=block, dephts=[1, 1, 3, 1], dims=[32, 64, 128, 256])
        self.network.A.requires_grad_(False)
        self.network.At.requires_grad_(False)

    def forward(self, y):
        net = self.network
        net.observed = y
        placeholder = y.new_zeros(y.shape[0], 1, y.shape[2] * net.imsize, y.shape[3] * net.imsize)
        return net(placeholder)

def make_external(method, phi, block):
    constructor = {'usbnet': USBMeasurements, 'nestd': NesTDMeasurements}[method]
    return constructor(phi, block).to(phi.device)
